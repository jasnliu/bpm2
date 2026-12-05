"""Estimate long:short eighth-note timing between immutable quarter-note anchors."""
from dataclasses import dataclass

import numpy as np
import soxr
from scipy import fft, ndimage, signal

RATE, HOP, WINDOW = 22050, 55, 512
# Include a small tolerance on the early side for slightly pushed straight eighths.
SEARCH = (0.465, 0.82)
PRIOR_PHASE = 2 / 3
BANDS = ((70, 250), (250, 900), (900, 2600), (2600, 5500), (5500, 10500))


@dataclass(frozen=True)
class Candidate:
    phase: float
    score: float
    bands: int


@dataclass(frozen=True)
class SwingInterval:
    quarter_s: float
    next_quarter_s: float
    offbeat_s: float
    phase: float
    ratio: float
    status: str
    reason: str
    candidate_s: float | None
    onset_score: float
    supporting_bands: int


def onset_envelopes(audio, sr):
    """Multiband positive log-spectral flux; combine channel magnitudes, not waveforms."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if sr != RATE:
        x = soxr.resample(x, sr, RATE)
    level = np.quantile(np.abs(x[::max(1, len(x)//100000)]), 0.98)
    window = signal.windows.hann(WINDOW, sym=False).astype(np.float32)
    x = np.pad(x, ((WINDOW//2, WINDOW//2), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0)[::HOP]
    freqs = fft.rfftfreq(WINDOW, 1/RATE)
    bins = [(freqs >= lo) & (freqs < hi) for lo, hi in BANDS]
    flux = np.zeros((len(frames), len(bins)), np.float32)
    scale = 160.0 / (window.sum() * max(0.001, level))
    # Bound FFT working memory independently of track length.
    previous = None
    for i in range(0, len(frames), 512):
        mag = np.abs(fft.rfft(frames[i:i+512] * window, axis=-1)).mean(axis=1)
        mag = np.log1p(mag * scale)
        if previous is None:
            previous = np.repeat(mag[:1], 2, axis=0)
        joined = np.concatenate((previous, mag))
        increase = np.maximum(0, joined[2:] - joined[:-2])
        flux[i:i+len(mag)] = np.column_stack([increase[:, b].mean(axis=1) for b in bins])
        previous = joined[-2:]
    flux = ndimage.gaussian_filter1d(flux, 1.15, axis=0, mode='nearest')
    # Robust against decaying notes, constant noise and changing local dynamics.
    # The song-level and absolute floors prevent near-silence from scoring as an attack.
    baseline = ndimage.median_filter(flux, size=(151, 1), mode='nearest')
    mad = ndimage.median_filter(np.abs(flux - baseline), size=(151, 1), mode='nearest')
    floor = np.maximum(0.002, 0.27 * np.quantile(flux, 0.88, axis=0))
    z = np.maximum(0, flux-baseline) / np.maximum(1.4826*mad, floor)
    # Rectified flux can lead the actual attack in a centered Hann window.
    times = (np.arange(len(frames))*HOP + 0.075*WINDOW) / RATE
    return times, z


def interval_candidates(times, z, beats):
    # Allow a narrow-band cymbal attack or a simultaneous attack in several bands.
    ordered = np.sort(np.minimum(z, 18), axis=1)
    novelty = 0.45*ordered[:, -1] + 0.35*ordered[:, -2] + 0.20*ordered[:, -3]
    pk, props = signal.find_peaks(novelty, distance=round(0.029*RATE/HOP), prominence=0.65)
    ts = times[pk]
    amplitudes = novelty[pk]
    supports = (ndimage.maximum_filter1d(z, size=5, axis=0)[pk] >= 2.0).sum(axis=1)
    result = []
    for q, end in zip(beats, beats[1:]):
        duration = end-q
        lo, hi = np.searchsorted(ts, q + duration*np.array(SEARCH))
        candidates = []
        for j in range(lo, hi):
            score = min(amplitudes[j], 1.6*props['prominences'][j])
            if score >= 1.8:
                candidates.append(Candidate((ts[j]-q)/duration, float(score), int(supports[j])))
        result.append(sorted(candidates, key=lambda c: -c.score))
    return result


def _eligible(c):
    return (c.score >= 2.35 and c.bands >= 2) or c.score >= 4.5


def _context(all_candidates, i, c):
    """Each neighboring beat may cast at most one vote; repeated subdivisions matter."""
    votes = 0.0
    close = 0
    for j in range(max(0, i-4), min(len(all_candidates), i+5)):
        if j == i:
            continue
        weight = 1.0 / (1 + 0.35*(abs(j-i)-1))
        support = max((min(1, k.score/4) * np.exp(-0.5*((k.phase-c.phase)/0.038)**2)
                       for k in all_candidates[j] if _eligible(k)), default=0)
        votes += weight*support
        if support >= 0.58 and abs(j-i) <= 3:
            close += 1
    return votes, close


def choose_subdivisions(beats, all_candidates):
    phase, established = PRIOR_PHASE, False
    result = []
    for i, (q, end, candidates) in enumerate(zip(beats[:-1], beats[1:], all_candidates, strict=True)):
        span = end-q
        ranked = []
        for c in candidates:
            if not _eligible(c):
                continue
            votes, close = _context(all_candidates, i, c)
            near = np.exp(-0.5*((c.phase-phase)/0.056)**2)
            # Bounded onset strength prevents one loud syncopation from dominating.
            merit = min(c.score, 7) + 0.85*min(votes, 3.5) + 1.6*near
            ranked.append((merit, close, c))
        ranked.sort(key=lambda v: -v[0])
        chosen = ranked[0][2] if ranked else (candidates[0] if candidates else None)
        why = 'no_onset' if not candidates else 'weak_onset'
        status = 'held' if established else 'prior'
        if ranked:
            merit, close, c = ranked[0]
            step = abs(c.phase-phase)
            # Two comparably convincing, separated attacks often mean a fill; don't
            # average them into a time at which neither musician played.
            ambiguous = any(merit-m < 1.35 and abs(c.phase-v.phase)*span > 0.021
                            for m, _, v in ranked[1:])
            adjacent_agrees = any(
                _eligible(other) and abs(other.phase-c.phase) <= 0.042
                for j in (i-1, i+1) if 0 <= j < len(all_candidates)
                for other in all_candidates[j]
            )
            if ambiguous:
                why = 'competing_onsets'
            elif step > 0.12 and not adjacent_agrees and not (c.score >= 8 and c.bands >= 3):
                # An isolated, large displacement is more likely a fill than a new subdivision.
                why = 'uncorroborated_shift'
            elif step > 0.085 and close < 2 and not (
                    (close >= 1 and c.score >= 4.0) or (c.score >= 8 and c.bands >= 3)):
                why = 'uncorroborated_shift'
            elif c.score < 3.0 and (close < 1 or step > 0.075):
                why = 'weak_onset'
            elif established and step*span < 0.005:
                why = 'within_5ms'
            else:
                # A slightly anticipated straight upbeat is not evidence for reverse swing.
                phase = max(0.50, c.phase)
                established, status, why = True, 'measured', 'local_attack'
        offbeat = q + phase * span
        result.append(SwingInterval(q, end, offbeat, phase, phase/(1-phase), status, why,
                                    None if chosen is None else q+chosen.phase*span,
                                    0.0 if chosen is None else chosen.score,
                                    0 if chosen is None else chosen.bands))
    return result


def estimate_swing(audio, sr, beats):
    beats = np.asarray(beats, dtype=float)
    if beats.ndim != 1 or len(beats) < 2 or not np.isfinite(beats).all() or not np.all(np.diff(beats)>0):
        raise ValueError("Swing estimation needs at least two increasing quarter-note times.")
    if beats[0] < 0 or beats[-1]*sr >= len(audio):
        raise ValueError("Quarter-note anchors outside the input.")
    times, z = onset_envelopes(audio, sr)
    return choose_subdivisions(beats, interval_candidates(times, z, beats))
