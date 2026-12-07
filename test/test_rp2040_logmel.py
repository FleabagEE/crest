# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the RP2040 integer log-mel front end and its golden harness."""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
LOGMEL_DIR = ROOT_DIR / "analysis_scripts" / "rp2040_logmel"
if str(LOGMEL_DIR) not in sys.path:
    sys.path.insert(0, str(LOGMEL_DIR))

import export_logmel_norm_tables  # noqa: E402
import export_logmel_tables  # noqa: E402
import golden_logmel  # noqa: E402

TRAINING_REPO = golden_logmel.DEFAULT_TRAINING_REPO
# A checkout (or git archive) of the course repo's crest_integration branch, for the nas_v1 reference.
NAS_REPO = Path(os.environ.get("CREST_NAS_REPO", str(TRAINING_REPO)))
LEGACY = golden_logmel.Frontend(mode="legacy", training_repo=TRAINING_REPO)


def synthetic_frontend() -> golden_logmel.Frontend:
    """nas_v1 front end with made-up but realistic stats (log-mel mean -14..2, std 1.5..4.5)."""
    rng = np.random.default_rng(7)
    mean = rng.uniform(-14.0, 2.0, export_logmel_tables.N_MELS).astype(np.float32)
    std = rng.uniform(1.5, 4.5, export_logmel_tables.N_MELS).astype(np.float32)
    return golden_logmel.Frontend(mode="nas_v1", nas_repo=NAS_REPO, mean=mean, std=std, input_scale=0.0291,
                                  input_zero_point=-7, source={"manifest": "synthetic test stats"})


class TableTests(unittest.TestCase):
    """Tests covering the generated tables header."""

    def test_committed_tables_match_generator(self):
        # The committed header must be exactly what the librosa-based generator writes.
        """Validate the tables header is up to date."""
        committed = (ROOT_DIR / "sketches" / "common" / "crest_logmel_tables.h").read_text(encoding="utf-8")
        self.assertEqual(export_logmel_tables.render(export_logmel_tables.mel_matrix()), committed)

    def test_committed_128_mel_tables_match_generator(self):
        """The 128-mel header is exactly what the generator writes."""
        path = export_logmel_tables.output_path(128)
        self.assertEqual(path.name, "crest_logmel_tables_128.h")
        self.assertEqual(export_logmel_tables.render(export_logmel_tables.mel_matrix(128)), path.read_text(encoding="utf-8"))

    def test_sparse_mel_reconstructs_matrix(self):
        # Sparse runs times the global scale must reproduce the float matrix to uint16 precision.
        """Validate sparse mel encoding."""
        weights = export_logmel_tables.mel_matrix()
        starts, lengths, offsets, values, scale = export_logmel_tables.sparse_mel(weights)
        rebuilt = np.zeros_like(weights, dtype=np.float64)
        for m, (s, n, o) in enumerate(zip(starts, lengths, offsets)):
            rebuilt[m, s:s + n] = values[o:o + n] * scale
        self.assertLess(np.abs(rebuilt - weights).max(), scale)


class NormTableTests(unittest.TestCase):
    """Tests covering the per-mel normalization tables."""

    def test_affine_matches_float_pipeline(self):
        # rint(ln * a + b) must equal the float64 normalize-then-quantize away from rounding ties.
        """Validate the folded affine."""
        fe = synthetic_frontend()
        a, b = export_logmel_norm_tables.affine(fe.mean, fe.std, fe.input_scale, fe.input_zero_point)
        ln = np.random.default_rng(1).uniform(-14, 8, (200, len(a)))
        # nas/data.py adds the 1e-8 in float32 (std is a float32 array).
        denom = (fe.std + np.float32(1e-8)).astype(np.float64)
        direct = (ln - fe.mean.astype(np.float64)) / denom / fe.input_scale + fe.input_zero_point
        self.assertLess(np.abs(ln * a + b - direct).max(), 1e-9)

    def test_degenerate_std_is_rejected(self):
        """A zero std would overflow the int64 fold."""
        with self.assertRaises(ValueError):
            export_logmel_norm_tables.affine(np.zeros(4), np.zeros(4), 0.03, 0)


@unittest.skipUnless(shutil.which("g++") and (TRAINING_REPO / "training" / "features.py").exists(),
                     "needs g++ and the course training repo next to crest")
class HostGoldenTests(unittest.TestCase):
    """Tests running the host build of crest_logmel.h against the training front end."""

    def test_q31_matches_training_front_end(self):
        # Legacy q31 must stay within int8 rounding of the training log_mel on the synthetic clips.
        """Validate q31 host accuracy (legacy front end)."""
        with tempfile.TemporaryDirectory() as tmp:
            binary = golden_logmel.build_host(32, Path(tmp), LEGACY)
            for name, pcm in golden_logmel.synthetic_clips(1.0).items():
                ref = golden_logmel.reference(pcm, LEGACY)
                stats = golden_logmel.compare(ref, golden_logmel.reference_int8(ref, LEGACY),
                                              golden_logmel.run_host(binary, pcm))
                with self.subTest(clip=name):
                    self.assertEqual(stats["frames"], 98)
                    self.assertLess(stats["max_abs_err"], 0.01)
                    self.assertLessEqual(stats["int8_max_diff"], 1)
                    self.assertLess(stats["int8_diff_fraction"], 0.02)

    def test_vendored_kissfft_build_is_bit_exact(self):
        # The ESP32 build (vendored kissfft, no TFLM include path) must match the Chirale-path q31 build exactly.
        """Validate vendored kissfft bit-exactness, both front ends."""
        for fe in (LEGACY, synthetic_frontend()):
            with tempfile.TemporaryDirectory() as tmp:
                normal = golden_logmel.build_host(32, Path(tmp) / "normal", fe)
                vendored = golden_logmel.build_host(32, Path(tmp) / "vendored", fe, vendored=True)
                for name, pcm in golden_logmel.synthetic_clips(1.0).items():
                    a, b = golden_logmel.run_host(normal, pcm), golden_logmel.run_host(vendored, pcm)
                    with self.subTest(frontend=fe.mode, clip=name):
                        self.assertTrue(np.array_equal(a["ln_q16"], b["ln_q16"]))
                        self.assertTrue(np.array_equal(a["int8"], b["int8"]))


@unittest.skipUnless(shutil.which("g++"), "needs g++")
class CenteredFrontEndTests(unittest.TestCase):
    """Tests of the default (NAS v1) build that need no reference repo."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.fe = synthetic_frontend()
        cls.binary = golden_logmel.build_host(32, Path(cls.tmp.name), cls.fe)
        cls.legacy = golden_logmel.build_host(32, Path(cls.tmp.name) / "legacy", LEGACY)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_frame_counts(self):
        """1 + n / 160 frames: 101 per 1 s, 201 per 2 s."""
        for seconds, frames in ((1.0, 101), (2.0, 201)):
            pcm = golden_logmel.synthetic_clips(seconds)["noise_-20dB"]
            self.assertEqual(golden_logmel.run_host(self.binary, pcm)["ln_q16"].shape[0], frames)

    def test_centered_frames_are_shifted_zero_padded_frames(self):
        # Centered frame f of x equals legacy frame f of [200 zeros, x, 200 zeros].
        """Validate the edge padding."""
        pcm = golden_logmel.synthetic_clips(1.0)["chirp_-12dB"]
        centered = golden_logmel.run_host(self.binary, pcm)["ln_q16"]
        padded = golden_logmel.run_host(self.legacy, np.pad(pcm, (200, 200)))["ln_q16"]
        self.assertTrue(np.array_equal(centered, padded))

    def test_int8_is_rint_of_normalized_log_mel(self):
        # The int64 fold must give rint((ln - mean) / (std + 1e-8) / scale) + zp of the C log-mel itself.
        """Validate quantize() against exact arithmetic."""
        fe = self.fe
        for name, pcm in golden_logmel.synthetic_clips(1.0).items():
            out = golden_logmel.run_host(self.binary, pcm)
            ln = out["ln_q16"].astype(np.float64) / 65536.0
            denom = (fe.std + np.float32(1e-8)).astype(np.float64)
            exact = (ln - fe.mean.astype(np.float64)) / denom / fe.input_scale + fe.input_zero_point
            want = np.clip(np.rint(exact), -128, 127)
            # Skip values within 1e-6 of a rounding tie, where Q24/Q40 rounding may legitimately flip.
            clear = np.abs(np.abs(exact - np.floor(exact)) - 0.5) > 1e-6
            with self.subTest(clip=name):
                self.assertTrue(np.array_equal(out["int8"][clear], want[clear].astype(np.int8)))


@unittest.skipUnless(shutil.which("g++") and (NAS_REPO / "nas" / "data.py").exists(),
                     "needs g++ and a crest_integration checkout (set CREST_NAS_REPO)")
class NasReferenceTests(unittest.TestCase):
    """The default build against embedded-systme-project nas/data.py."""

    def test_q31_matches_nas_front_end(self):
        """Validate q31 host accuracy (nas_v1 front end, synthetic stats)."""
        fe = synthetic_frontend()
        with tempfile.TemporaryDirectory() as tmp:
            binary = golden_logmel.build_host(32, Path(tmp), fe)
            for name, pcm in golden_logmel.synthetic_clips(1.0).items():
                ref = golden_logmel.reference(pcm, fe)
                stats = golden_logmel.compare(ref, golden_logmel.reference_int8(ref, fe), golden_logmel.run_host(binary, pcm))
                with self.subTest(clip=name):
                    self.assertEqual(stats["frames"], 101)
                    self.assertLess(stats["max_abs_err"], 0.01)
                    self.assertLessEqual(stats["int8_max_diff"], 1)
                    self.assertLess(stats["int8_diff_fraction"], 0.02)

    def test_real_clip_crops_to_half_second(self):
        """wav_clip() crops a real file to 0.5 s with the host's own crops(samples=...)."""
        import scipy.io.wavfile
        fe = synthetic_frontend()
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as tmp:
            binary = golden_logmel.build_host(32, Path(tmp), fe)
            for seconds in (2.0, 0.3):  # longer than the window (centre crop) and shorter (zero pad)
                path = Path(tmp) / f"clip_{seconds}.wav"
                n = int(16000 * seconds)
                wave = 0.3 * np.sin(2 * np.pi * 700 * np.arange(n) / 16000) + 0.02 * rng.standard_normal(n)
                scipy.io.wavfile.write(path, 16000, (wave * 32767).astype(np.int16))
                pcm = golden_logmel.wav_clip(path, 0.5, fe)
                ref = golden_logmel.reference(pcm, fe)
                stats = golden_logmel.compare(ref, golden_logmel.reference_int8(ref, fe), golden_logmel.run_host(binary, pcm))
                with self.subTest(seconds=seconds):
                    self.assertEqual(len(pcm), 8000)
                    self.assertEqual(stats["frames"], 51)
                    self.assertLessEqual(stats["int8_max_diff"], 1)

    def test_q31_matches_nas_front_end_on_half_second_windows(self):
        """L = 0.5 s: 51 centred frames, same accuracy as the 1 s windows."""
        fe = synthetic_frontend()
        with tempfile.TemporaryDirectory() as tmp:
            binary = golden_logmel.build_host(32, Path(tmp), fe)
            for name, pcm in golden_logmel.synthetic_clips(0.5).items():
                self.assertEqual(len(pcm), 8000)
                ref = golden_logmel.reference(pcm, fe)
                stats = golden_logmel.compare(ref, golden_logmel.reference_int8(ref, fe), golden_logmel.run_host(binary, pcm))
                with self.subTest(clip=name):
                    self.assertEqual(stats["frames"], 51)
                    self.assertLess(stats["max_abs_err"], 0.01)
                    self.assertLessEqual(stats["int8_max_diff"], 1)
                    self.assertLess(stats["int8_diff_fraction"], 0.02)


if __name__ == "__main__":
    unittest.main()
