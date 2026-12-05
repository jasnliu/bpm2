# Offline Beat This! metronome

`song1_metronome.wav` is the complete music from `song1.wav` with a centered, 35 ms synthesized wooden tick on each detected beat. All ticks have the same sound, including downbeats. On this clip the model found four beats per bar. Ticks follow the performance; they are not quantized to a constant BPM, and no count-in is added.

## Use

On this machine the CPU environment and checkpoint are already installed. From this directory:

```bash
./run.sh another_song.wav                 # writes another_song_metronome.wav
./run.sh song1.wav -o quieter.wav --tick-db -16
./run.sh --force                          # regenerates song1_metronome.wav
```

For a fresh installation on x86-64 Linux, run `./setup.sh` (tested with Python 3.12). It creates a local `.venv`, installs matching CPU builds of PyTorch and torchaudio, and downloads the official checkpoint if it is missing. Subsequent runs are offline. Run the mixer tests with `.venv/bin/python -m unittest -v`.

## How it works

The detector is the pretrained [JKU Beat This!](https://github.com/CPJKU/beat_this/tree/v1.1.0) `small0` model, via the official `Audio2Beats` API with default minimal postprocessing (no DBN). The mono analysis copy goes to the model; the mix uses the original channels at the original sample rate. A tick starts at each predicted beat time, rounded to the nearest source sample. Reported BPM is 60 divided by the median inter-beat interval, not the timing source for the clicks. A model beat is an estimated musical pulse; it need not correspond to a notated quarter note in every piece.

The output retains the source channel count, frame count, sample rate, and PCM/float subtype. A tick that crosses the end is shortened. Source gain stays at unity unless the mix would reach full scale; in that case a single gain adjustment avoids clipping the mix. The source WAV is never overwritten. Existing outputs require `--force`.

## Verified example

- Input: `song1.wav`; output: `song1_metronome.wav` (25.563 s, stereo, 48 kHz, 32-bit float).
- 65 ticks from 0.140 s to 25.560 s; median beat interval 0.400 s (150 BPM).
- Mix gain 0.00 dB. Samples are identical to the input outside the tick windows. The last tick is shortened to the 148 samples remaining in the source.
- The upstream checkpoint is in `models/small0.ckpt`, with the original MIT license in `models/LICENSE`. Its SHA-256 is checked before loading.

## Jazz swing: quarter notes + swung eighths

```bash
./run.sh --swing song1.wav                 # writes song1_swing_metronome.wav and .csv
./run.sh --swing another.wav --offbeat-db -17
```

The quarter notes still come from exactly the same Beat This! `small0` detector. Swing is a separate, offline signal-analysis step on the **original music**, not on the click mix. It adds a shorter, higher offbeat click (25 ms, -15 dBFS by default) between every two quarters without duplicating the on-beat click. There is no invented pickup or extrapolated ending.

**Reading the ratio:** If the quarter times are `q1` and `q2` and the offbeat is at `e`, the reported number is `(e - q1) / (q2 - e)`: 1 means straight, 2 means a 2:1 long–short pair. For a 400 ms quarter at 2:1, the offbeat falls about 267 ms after the first quarter. Holding the ratio preserves the *fraction* of each actual quarter interval, not a fixed number of milliseconds.

**How the estimate changes:** The detector looks for attacks in five frequency bands on a roughly 2.5 ms grid. It searches 46.5–82% into each quarter; slightly early straight attacks are interpreted as straight, so the rendered range is 50–82%. It scores distinct attacks against the local background and checks timing agreement in up to four neighboring intervals on either side. Competing attacks, unsupported large shifts, weak evidence, or changes smaller than 5 ms keep the previous ratio. A strong isolated attack can still establish a change. Before the first reliable observation, 2:1 is an explicit fallback, **not** a measurement. These rules estimate an ensemble subdivision, not individual instruments’ phrasing; displaced accents or busy fills can still mislead them.

**Per-interval CSV:** `quarter_s`, `offbeat_s`, and `next_quarter_s` are the click times. `swing_ratio_long_to_short` and `offbeat_fraction` are the values **used** for rendering. `status` identifies a measured ratio, a held ratio, or the initial prior; `reason` says why. `candidate_onset_s` may be blank or may describe an attack that was rejected, so it is not necessarily the rendered offbeat. `onset_score` is a relative strength score, not a calibrated probability.

**song1 check:** 65 unchanged quarters and 64 offbeats; among the 64 intervals, 20 took a measured ratio, 43 retained the previous ratio, and the first used the fallback. The median rendered ratio was 2.15:1. Differencing the swing WAV against the quarter-only WAV showed changes only inside the 64 offbeat windows, no overlapping clicks and no clipping. Tests with changing tempo, known swing ratios and missing offbeats verify timing and carry-forward behavior; the recording itself has no hand-labeled swing ground truth.
