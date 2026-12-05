"""Overlay the offline Beat This! small0 beat times on the original WAV."""
import argparse
import csv
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models" / "small0.ckpt"
SMALL0_SHA256 = "6074be2c4d490c5f6101fcc374a1ec72ae93456e23bb6019783b849f5dc7d47b"
TICK_SECONDS = 0.035


def detect_beats(audio, sr):
    import torch
    from beat_this.inference import Audio2Beats

    if not CHECKPOINT.is_file():
        raise ValueError("Missing small0 weights. Run ./setup.sh first.")
    with CHECKPOINT.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SMALL0_SHA256:
            raise ValueError("small0 checkpoint checksum mismatch; not loading it.")
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    tracker = Audio2Beats(str(CHECKPOINT), device="cpu", dbn=False)
    beats, _downbeats = tracker(audio.mean(axis=1, dtype=np.float32), sr)
    return np.asarray(beats, dtype=np.float64)


def make_tick(sr, db, *, offbeat=False):
    """A centered, short wooden click, synthesized locally (no sound asset)."""
    duration, decay, f1, f2 = (0.025, 0.004, 2150, 3220) if offbeat else (TICK_SECONDS, 0.006, 1560, 2470)
    t = np.arange(max(3, round(duration * sr))) / sr
    env = (1 - np.exp(-t / 0.00035)) * np.exp(-t / decay)
    tone = np.sin(2 * np.pi * f1 * t) + 0.45 * np.sin(2 * np.pi * f2 * t)
    tick = tone * env * np.minimum(1, (t[-1] - t) / 0.003)
    return tick * (10 ** (db / 20) / np.max(np.abs(tick)))


def mix_ticks(audio, sr, beats, db, *, offbeats=None, offbeat_db=-15.0):
    """Use the actual beat times, not a grid extrapolated from their median."""
    if not np.isfinite(db) or not -80 <= db <= 0:
        raise ValueError("Tick level must be between -80 and 0 dBFS.")
    if not len(beats):
        raise ValueError("No beats detected. No output written.")
    if not np.isfinite(beats).all() or np.any(np.diff(beats) <= 0):
        raise ValueError("Invalid beat timestamps.")
    starts = np.rint(beats * sr).astype(np.int64)
    if starts[0] < 0 or starts[-1] >= len(audio):
        raise ValueError("Beat outside the audio duration.")
    mix = audio.copy()
    _add_ticks(mix, starts, make_tick(sr, db), sr)
    if offbeats is not None:
        if not np.isfinite(offbeat_db) or not -80 <= offbeat_db <= 0:
            raise ValueError("Offbeat level must be between -80 and 0 dBFS.")
        offbeats = np.asarray(offbeats)
        if len(offbeats) != len(starts)-1 or not np.isfinite(offbeats).all():
            raise ValueError("Expected one finite offbeat per complete quarter interval.")
        off_starts = np.rint(offbeats * sr).astype(np.int64)
        if np.any(off_starts <= starts[:-1]) or np.any(off_starts >= starts[1:]):
            raise ValueError("Offbeat does not lie strictly between its two quarters.")
        _add_ticks(mix, off_starts, make_tick(sr, offbeat=True, db=offbeat_db), sr)
    peak = np.max(np.abs(mix))
    # Leave the original level untouched unless full scale would be exceeded.
    gain = 0.99 / peak if peak >= 1.0 else 1.0
    if gain != 1.0:
        mix *= gain
    return mix, gain


def _add_ticks(mix, starts, tick, sr):
    for start in starts:
        n = min(len(tick), len(mix) - start)
        fragment = tick[:n]
        if n < len(tick):  # End-of-file beat: fade only its tail, never extend the song.
            fade = min(max(2, round(0.001 * sr)), n)
            fragment = fragment.copy()
            fragment[-fade:] *= np.linspace(1, 0, fade)
        mix[start:start+n] += fragment[:, None]


def _check_target(source, output, force):
    if output.resolve() == source.resolve() or (output.exists() and output.samefile(source)):
        raise ValueError("Refusing to overwrite the input WAV.")
    if output.exists() and not force:
        raise ValueError(f"Output already exists: {output}. Use --force to replace the mix.")


def _render(source, output, db, force, swing, offbeat_db):
    if not source.is_file():
        raise ValueError(f"Input not found: {source}")
    _check_target(source, output, force)
    if output.suffix.lower() != ".wav":
        raise ValueError("Use a .wav output filename.")
    if swing:
        report = output.with_suffix(".csv")
        _check_target(source, report, force)
    info = sf.info(source)
    if info.format not in ("WAV", "WAVEX", "RF64") or info.subtype not in (
        "PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"
    ):
        raise ValueError("Expected uncompressed PCM or floating-point WAV audio.")
    audio, sr = sf.read(source, dtype="float64", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Input WAV is empty or has non-finite samples.")
    beats = detect_beats(audio, sr)
    intervals = []
    if swing:
        from swing import estimate_swing
        intervals = estimate_swing(audio, sr, beats)
    mixed, gain = mix_ticks(audio, sr, beats, db, offbeat_db=offbeat_db,
                            offbeats=[v.offbeat_s for v in intervals] if swing else None)
    # Publish only a completely written file, and honor no-overwrite even if raced.
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".wav", delete=False) as f:
        tmp = Path(f.name)
    staged = [(tmp, output)]
    try:
        sf.write(tmp, mixed, sr, format=info.format, subtype=info.subtype)
        if swing:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                             dir=output.parent, delete=False) as f:
                staged.append((Path(f.name), report))
                writer = csv.writer(f)
                writer.writerow(["interval", "quarter_s", "offbeat_s", "next_quarter_s",
                                 "swing_ratio_long_to_short", "offbeat_fraction", "status",
                                 "reason", "candidate_onset_s", "onset_score", "supporting_bands"])
                for i, v in enumerate(intervals, 1):
                    writer.writerow([i, f"{v.quarter_s:.9f}", f"{v.offbeat_s:.9f}",
                                     f"{v.next_quarter_s:.9f}", f"{v.ratio:.9f}", f"{v.phase:.9f}",
                                     v.status, v.reason,
                                     "" if v.candidate_s is None else f"{v.candidate_s:.9f}",
                                     f"{v.onset_score:.3f}", v.supporting_bands])
        for tmp_path, target in staged:
            if force:
                os.replace(tmp_path, target)
            else:
                os.link(tmp_path, target)
    finally:
        for tmp_path, _ in staged:
            tmp_path.unlink(missing_ok=True)
    return beats, gain, intervals


def render(source, output, db, force=False):
    beats, gain, _ = _render(source, output, db, force, False, -15.0)
    return beats, gain


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, nargs="?", default=ROOT / "song1.wav")
    p.add_argument("-o", "--output", type=Path, help="default: <source>_metronome.wav, or <source>_swing_metronome.wav with --swing")
    p.add_argument("--tick-db", type=float, default=-11.0, help="tick peak in dBFS (default: -11)")
    p.add_argument("--swing", action="store_true", help="also click the swung eighths and write per-interval ratios to CSV")
    p.add_argument("--offbeat-db", type=float, default=-15.0, help="swung offbeat peak in dBFS (default: -15)")
    p.add_argument("--force", action="store_true", help="replace an existing output, never the input")
    args = p.parse_args()
    suffix = "_swing_metronome.wav" if args.swing else "_metronome.wav"
    output = args.output or args.source.with_name(args.source.stem + suffix)
    try:
        beats, gain, intervals = _render(args.source, output, args.tick_db, args.force, args.swing, args.offbeat_db)
    except (ValueError, OSError, RuntimeError) as exc:
        p.exit(1, f"Error: {exc}\n")
    tempo = f"{60 / np.median(np.diff(beats)):.1f} BPM (median)" if len(beats) >= 2 else "tempo unknown"
    counts = f"{len(beats)} quarter ticks + {len(intervals)} swung offbeat ticks" if args.swing else f"{len(beats)} ticks"
    print(f"{output}: {counts}, {tempo}, mix gain {20 * np.log10(gain):.2f} dB")
    if args.swing:
        print(f"Per-interval timing and evidence: {output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
