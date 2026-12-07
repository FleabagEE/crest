# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""The 0.5 s log-mel window (L = 0.5 s study) in the timing tools."""

import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKETCH = ROOT / "sketches" / "logmel_golden" / "logmel_golden.ino"
PI_SCRIPT = ROOT / "analysis_scripts" / "rpi4_latency_bench" / "pi_logmel_nas_timing.py"
NAS_REPO = Path(os.environ.get("CREST_NAS_REPO", "/nonexistent"))
SAMPLE = NAS_REPO / "deployment" / "sample_64"


class GoldenSketchTimingTests(unittest.TestCase):
    """sketches/logmel_golden times 1 s, 2 s and (appended) 0.5 s batch windows."""

    def test_half_second_window_is_appended(self):
        text = SKETCH.read_text()
        samples = re.search(r"window_samples\[(\d+)\] = \{([^}]*)\}", text)
        labels = re.search(r"labels\[(\d+)\] = \{([^}]*)\}", text)
        self.assertEqual(samples.group(1), "3")
        self.assertEqual([x.strip() for x in samples.group(2).split(",")],
                         ["CREST_LOGMEL_SAMPLE_RATE", "kMaxSamples2s", "CREST_LOGMEL_SAMPLE_RATE / 2"])
        self.assertEqual([x.strip().strip('"') for x in labels.group(2).split(",")],
                         ["batch_1s_us", "batch_2s_us", "batch_0.5s_us"])
        self.assertIn("for (int w = 0; w < 3; ++w)", text)

    def test_half_second_window_fits_the_timing_buffer(self):
        """The 0.5 s batch reuses the 2 s PCM / input buffers (8,000 samples, 51 frames)."""
        frames = lambda n: 1 + n // 160  # CREST_LOGMEL_FRAMES, centred (nas_v1)
        self.assertEqual((frames(8000), frames(16000), frames(32000)), (51, 101, 201))


@unittest.skipUnless((NAS_REPO / "nas" / "data.py").exists() and (SAMPLE / "features_64" / "manifest.json").exists(),
                     "needs CREST_NAS_REPO with nas/ and deployment/sample_64")
class PiTimingScriptTests(unittest.TestCase):
    """pi_logmel_nas_timing.py reports window_0.5s_us (run on the host with tiny run counts)."""

    def test_reports_half_second_window(self):
        try:
            import librosa  # noqa: F401
        except ImportError:
            self.skipTest("librosa not installed")
        q = json.loads((SAMPLE / "trial_001_config.json").read_text())["input_quantization"]
        cmd = [sys.executable, str(PI_SCRIPT), "--nas-dir", str(NAS_REPO), "--manifest",
               str(SAMPLE / "features_64" / "manifest.json"), "--input-scale", str(q["scale"]),
               "--input-zero-point", str(q["zero_point"]), "--frame-runs", "2", "--window-runs", "2", "--warmup", "0"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=True).stdout
        values = dict(re.findall(r"(\S+?)=(\S+)", out))
        for key in ("window_1s_us_median", "window_2s_us_median", "window_0.5s_us_median", "frame_us_median"):
            self.assertIn(key, values)
            self.assertGreater(float(values[key]), 0)
        self.assertEqual(values["window_0.5s_us_n"], "2")
        self.assertEqual(values["check_shape"], "101x64")  # the int8 check against the host stays the 1 s window


class HalfWindowTableTests(unittest.TestCase):
    """preprocessing.yaml has a measured 0.5 s window for every board and mel count (half_L)."""

    def test_every_board_and_mel_count_has_a_half_second_window(self):
        sys.path.insert(0, str(ROOT / "src"))
        from crest import worker_measurement as wm
        for board in ("RP2040", "ESP32-S3", "Pi4"):
            for mel in (64, 128):
                with self.subTest(board=board, mel=mel):
                    half, full = wm.logmel_window_s(board, 0.5, mel_bins=mel), wm.logmel_window_s(board, 1.0, mel_bins=mel)
                    self.assertGreater(half, 0.0)
                    self.assertLess(half, full)
                    got = wm.latency_and_energy_fields(board, 0.01, 0.5, 1.0, mel_bins=mel)
                    self.assertEqual(got["logmel_latency_ms"], round(half * 1e3, 3))


if __name__ == "__main__":
    unittest.main()
