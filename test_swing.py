import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from metronome import _render, make_tick, mix_ticks
from swing import Candidate, PRIOR_PHASE, choose_subdivisions, estimate_swing


class SwingTests(unittest.TestCase):
    def test_known_variable_tempo_swing_and_missing_offbeats(self):
        # Uneven quarters and changes to several non-triplet ratios; opposite-polarity
        # channels would cancel if the onset detector averaged the waveforms.
        sr = 44100
        rng = np.random.default_rng(41)
        phases = [None]*2 + [.50]*5 + [.615]*5 + [None]*6 + [.75]*6 + [None]*4 + [.56]*6
        beats = np.r_[.18, .18 + np.cumsum(rng.uniform(.36, .60, len(phases)))]
        x = np.zeros((round((beats[-1]+.08)*sr), 2))

        def add(sec, wave):
            pos = round(sec*sr)
            x[pos:pos+len(wave)] += wave[:, None]*np.array([[1, -1]])

        for q in beats:
            add(q, make_tick(sr, -12))
        t = np.arange(round(.039*sr))/sr
        for i, phase in enumerate(phases):
            if phase is not None:
                upbeat = .13*np.exp(-t/.007)*(rng.normal(0, .3, len(t)) + np.sin(2*np.pi*3600*t))
                add(beats[i] + phase*(beats[i+1]-beats[i]), upbeat)
        result = estimate_swing(x, sr, beats)
        self.assertEqual(len(result), len(beats)-1)
        previous = PRIOR_PHASE
        for r, phase in zip(result, phases, strict=True):
            if phase is None:
                self.assertIn(r.status, ('prior', 'held'))
                self.assertEqual(r.phase, previous)
            else:
                truth = r.quarter_s + phase*(r.next_quarter_s-r.quarter_s)
                self.assertAlmostEqual(r.offbeat_s, truth, delta=.008)
            self.assertAlmostEqual(r.ratio, (r.offbeat_s-r.quarter_s)/(r.next_quarter_s-r.offbeat_s))
            previous = r.phase

    def test_no_onsets_in_sustain(self):
        sr = 22050
        t = np.arange(4*sr)/sr
        audio = .04*np.sin(2*np.pi*500*t)
        for x in (audio, 0*t):
            r = estimate_swing(x, sr, np.arange(.15, 3.80, .40))
            self.assertTrue(all(i.phase == PRIOR_PHASE and i.status == 'prior' for i in r))

    def test_fill_and_isolated_outlier_do_not_shift_prior_estimate(self):
        beats = np.arange(5)*.4
        candidates = [[Candidate(.65, 5, 3)], [Candidate(.59, 5, 3), Candidate(.70, 5, 3)],
                      [Candidate(.805, 5, 2)], []]
        r = choose_subdivisions(beats, candidates)
        self.assertEqual(r[0].status, 'measured')
        self.assertEqual([i.phase for i in r], [.65]*4)
        self.assertEqual([i.reason for i in r[1:]], ['competing_onsets','uncorroborated_shift','no_onset'])

    def test_single_anchor_is_not_an_interval(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            estimate_swing(np.zeros(48000), 48000, [.25])

    def test_swing_render_and_report_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder)/'source.wav'
            out = Path(folder)/'mixed.wav'
            sr = 24000
            t = np.arange(sr)/sr
            x = np.column_stack([.05*np.sin(2*np.pi*440*t), .06*np.cos(2*np.pi*440*t)]).astype('float32')
            sf.write(src, x, sr, subtype='FLOAT')
            beats = np.array([.08,.46,.90])
            with patch('metronome.detect_beats', return_value=beats):
                _, gain, intervals = _render(src, out, -11, False, True, -15)
            self.assertEqual(gain, 1.)
            self.assertEqual(intervals[0].status, 'prior')
            with out.with_suffix('.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            quarter_only, _ = mix_ticks(x.astype(float), sr, beats, -11)
            mixed, osr = sf.read(out, always_2d=True)
            self.assertEqual(sr, osr)
            rest = np.ones(len(x), dtype=bool)
            for row in rows:
                c = round(float(row['offbeat_s'])*sr)
                seg = slice(c,c+round(.025*sr))
                rest[seg] = False
                self.assertGreater(np.max(np.abs(mixed[seg]-quarter_only[seg])), .1)
            np.testing.assert_array_equal(quarter_only.astype('float32')[rest], mixed[rest])
            np.testing.assert_array_equal(sf.read(src)[0], x)
            # A pre-existing timing report is protected even when the WAV is gone.
            out.unlink()
            with self.assertRaisesRegex(ValueError, "already exists"):
                _render(src, out, -11, False, True, -15)
            self.assertFalse(out.exists())
