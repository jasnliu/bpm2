import tempfile
import unittest
from pathlib import Path

import numpy as np

from metronome import TICK_SECONDS, mix_ticks, render


class MetronomeTests(unittest.TestCase):
    def test_uneven_beats_on_both_channels_and_cropped_at_eof(self):
        sr = 48000
        audio = np.tile([0.01, -0.05], (sr, 1))
        beats = np.array([0.14, 0.58, 0.997])
        mixed, gain = mix_ticks(audio, sr, beats, -11)
        self.assertEqual(gain, 1.)
        self.assertEqual(mixed.shape, audio.shape)
        difference = mixed - audio
        in_tick = np.zeros(len(audio), dtype=bool)
        for start in np.rint(beats * sr).astype(int):
            window = slice(start, start + round(TICK_SECONDS * sr))
            in_tick[window] = True
            self.assertGreater(np.max(np.abs(difference[window])), 0.2)
        np.testing.assert_array_equal(audio[~in_tick], mixed[~in_tick])
        np.testing.assert_allclose(difference[:, 0], difference[:, 1], atol=1e-14)
        np.testing.assert_array_equal(audio[-1], mixed[-1])

    def test_no_clipping_when_source_has_no_headroom(self):
        audio = np.full((16000, 1), 0.98)
        mixed, gain = mix_ticks(audio, 16000, np.array([0.5]), -6)
        self.assertLess(gain, 1.)
        self.assertLess(np.max(np.abs(mixed)), 1.)
        self.assertAlmostEqual(mixed[0, 0], gain * audio[0, 0])

    def test_no_beats_is_not_a_successful_mix(self):
        with self.assertRaisesRegex(ValueError, "No beats"):
            mix_ticks(np.zeros((1000, 2)), 48000, np.array([]), -11)

    def test_input_and_preexisting_output_protected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'input.wav'
            path.write_bytes(b'original')
            alias = path.with_name('alias.wav')
            alias.hardlink_to(path)
            for target in (path, alias):
                with self.assertRaisesRegex(ValueError, "overwrite the input"):
                    render(path, target, -11, force=True)
            other = path.with_name('out.wav')
            other.write_bytes(b'previous')
            with self.assertRaisesRegex(ValueError, "already exists"):
                render(path, other, -11)
            self.assertEqual(path.read_bytes(), b'original')
            self.assertEqual(other.read_bytes(), b'previous')
