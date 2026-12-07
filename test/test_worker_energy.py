# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the NAS worker's energy function (src/crest/worker_energy.py)."""

import math
import tempfile
import unittest
from pathlib import Path

import yaml

from crest import worker_energy as we

ee = we.estimator()
SUMMARIES = [ee.DEFAULT_RP2040_CSV, ee.DEFAULT_ESP32S3_CSV, ee.DEFAULT_RPI4_CSV]
SC_MODELS = [f"DSCNN_64_SC_{w}_{d}_int8" for w in ("1", "5", "25") for d in ("1s", "2s")]


def empty_measured(src, dst):
    """Copy of board_power_measured.yaml with no samples and no P_* blocks (the 'nothing measured yet' case)."""
    data = yaml.safe_load(Path(src).read_text())
    for entry in data.get("boards", {}).values():
        for key in [k for k in entry if k.startswith("P_")]:
            del entry[key]
        for state in entry.get("states", {}) or {}:
            entry["states"][state] = []
    Path(dst).write_text(yaml.safe_dump(data))
    return Path(dst)


def sc_pairs():
    """Measured DSCNN_64_SC pairs on every board (the Pi at 1 and 4 threads)."""
    return [p for p in ee.load_pairs(SUMMARIES) if p.model in SC_MODELS and p.status == "ok"
            and p.xnnpack != "off"]


class EstimatorAgreementTests(unittest.TestCase):
    """The worker function must reproduce estimate_energy.py exactly."""

    def test_six_sc_models_match_estimator(self):
        """Streaming energy for the six DSCNN_64_SC models, all boards, S = L and S = 2L."""
        power, prep = ee.load_power(), ee.load_preprocessing()
        pairs = sc_pairs()
        self.assertEqual({p.model for p in pairs}, set(SC_MODELS))
        self.assertEqual({(p.board, p.threads) for p in pairs}, {("rp2040", 1), ("esp32s3", 1), ("rpi4", 1), ("rpi4", 4)})
        checked = infeasible = missing = 0
        for pair in pairs:
            for S in (pair.window_s, 2 * pair.window_s):
                ref = ee.estimate(pair, pair.window_s, S, power, None, "streaming", prep)
                with self.subTest(model=pair.model, board=pair.board, threads=pair.threads, S=S):
                    if ref.reason == "no preprocessing timing":
                        # Pi 4T is pending for the NAS v1 front end: missing data raises, never 0 mJ.
                        with self.assertRaises(we.MissingLogmelTiming):
                            we.energy_per_window_mj(pair.board, pair.latency_s, pair.window_s, S, threads=pair.threads)
                        missing += 1
                        continue
                    if not ref.feasible:
                        with self.assertRaises(we.InfeasibleTiming):
                            we.energy_per_window_mj(pair.board, pair.latency_s, pair.window_s, S, threads=pair.threads)
                        infeasible += 1
                        continue
                    got = we.energy_per_window_mj(pair.board, pair.latency_s, pair.window_s, S, threads=pair.threads)
                    self.assertAlmostEqual(got.energy_mj_low, ref.energy_j["low"] * 1e3, places=9)
                    self.assertAlmostEqual(got.energy_mj_high, ref.energy_j["high"] * 1e3, places=9)
                    self.assertAlmostEqual(got.energy_mj, (ref.energy_j["low"] + ref.energy_j["high"]) * 500, places=9)
                    self.assertAlmostEqual(got.active_s, ref.active_s, places=12)
                    self.assertAlmostEqual(got.listen_duty, ref.duty, places=12)
                    self.assertGreater(got.energy_mj_low, 0.0)
                    self.assertEqual(got.energy_source, "estimated")
                    checked += 1
        # 6 models x 4 board configs x 2 strides; the RP2040 SC_1 models cannot keep up,
        # and the Pi's 4-thread log-mel timing is pending (12 cases).
        self.assertEqual(checked + infeasible + missing, 48)
        self.assertGreater(infeasible, 0)
        self.assertEqual(missing, 12)

    def test_hand_computed_streaming_values(self):
        """Independent check from the YAML numbers, both branches (SC_5_1s on the RP2040)."""
        power = yaml.safe_load(ee.DEFAULT_POWER.read_text())["boards"]["rp2040"]
        prep = yaml.safe_load(ee.DEFAULT_PREPROCESSING.read_text())
        frame, hop = prep["boards"]["rp2040"]["threads_1"]["frame_s"], prep["hop_s"]
        pair = next(p for p in sc_pairs() if p.model == "DSCNN_64_SC_5_1s_int8" and p.board == "rp2040")
        t = frame + pair.latency_s
        duty = frame / hop
        for i, bound in ((0, "low"), (1, "high")):
            pa, pl, ps = power["P_active"]["watts"][i], power["P_listen"]["watts"][i], power["P_sleep"]["watts"][i]
            pl_eff = pl + duty * (pa - pl)
            same = pa * t + pl_eff * (1.0 - t)                       # S = L = 1 s
            duty_cycled = pa * t + pl_eff * 1.0 + ps * (3.0 - 1.0 - t)  # L = 1 s, S = 3 s
            e1 = we.energy_per_window_mj("RP2040", pair.latency_s, 1.0, 1.0)
            e3 = we.energy_per_window_mj("RP2040", pair.latency_s, 1.0, 3.0)
            self.assertAlmostEqual(getattr(e1, f"energy_mj_{bound}"), same * 1e3, places=9)
            self.assertAlmostEqual(getattr(e3, f"energy_mj_{bound}"), duty_cycled * 1e3, places=9)


class MissingDataTests(unittest.TestCase):
    """Missing data raises; it is never reported as zero energy."""

    def test_unmeasured_mel_count(self):
        """96 mels have no measured log-mel timing (64 and 128 do)."""
        with self.assertRaises(we.MissingLogmelTiming):
            we.energy_per_window_mj("ESP32-S3", 0.05, 1.0, 1.0, mel_bins=96)

    def test_unmeasured_thread_count(self):
        """The RP2040 has no 4-thread log-mel timing."""
        with self.assertRaises(we.MissingLogmelTiming):
            we.energy_per_window_mj("RP2040", 0.1, 1.0, 1.0, threads=4)

    def test_unknown_board(self):
        """Unknown boards are rejected."""
        with self.assertRaises(we.UnknownBoard):
            we.energy_per_window_mj("nano33ble", 0.1, 1.0, 1.0)

    def test_pending_entry(self):
        """A pending preprocessing entry counts as missing."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prep.yaml"
            path.write_text("hop_s: 0.01\nboards:\n  esp32s3:\n    threads_1:\n      pending: true\n")
            with self.assertRaises(we.MissingLogmelTiming):
                we.energy_per_window_mj("ESP32-S3", 0.05, 1.0, 1.0, preprocessing_path=path)

    def test_entry_without_mel_count(self):
        """An entry that does not state its mel count is not assumed to be 64-mel."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prep.yaml"
            path.write_text("hop_s: 0.01\nboards:\n  esp32s3:\n    threads_1:\n      frame_s: 0.0006\n"
                            "      window_s: {1: 0.06}\n")
            with self.assertRaises(we.MissingLogmelTiming):
                we.energy_per_window_mj("ESP32-S3", 0.05, 1.0, 1.0, preprocessing_path=path)

    def test_naive_window_missing(self):
        """The naive design needs a timing for the window length."""
        with self.assertRaises(we.MissingLogmelTiming):
            we.energy_per_window_mj("ESP32-S3", 0.05, 1.5, 1.5, design="naive")

    def test_infeasible_timing(self):
        """Too slow for the stride is infeasible; with S > L, t > S - L now overlaps instead (2026-12-06)."""
        with self.assertRaises(we.InfeasibleTiming):
            we.energy_per_window_mj("RP2040", 2.8, 1.0, 1.0)
        overlap = we.energy_per_window_mj("RP2040", 0.6, 1.0, 1.5)  # t > S - L = 0.5 s: compute overlaps listening
        self.assertGreater(overlap.energy_mj, 0.0)
        with self.assertRaises(we.InfeasibleTiming):
            we.energy_per_window_mj("RP2040", 1.6, 1.0, 1.5)  # t > S is still infeasible

    def test_bad_inputs(self):
        """Negative or non-finite times and unknown options are rejected."""
        for args in ((-0.1, 1.0, 1.0), (math.nan, 1.0, 1.0), (0.1, 0.0, 1.0)):
            with self.assertRaises(ValueError):
                we.energy_per_window_mj("RP2040", *args)
        with self.assertRaises(ValueError):
            we.energy_per_window_mj("RP2040", 0.1, 1.0, 1.0, design="batch")
        with self.assertRaises(ValueError):
            we.energy_per_window_mj("RP2040", 0.1, 1.0, 1.0, power_source="guess")


class PowerSourceTests(unittest.TestCase):
    """The measured switch reads board_power_measured.yaml."""

    def test_measured_without_samples_falls_back_and_says_so(self):
        """No samples yet: datasheet numbers, energy_source stays 'estimated'."""
        a = we.energy_per_window_mj("ESP32-S3", 0.033, 1.0, 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = empty_measured(ee.DEFAULT_MEASURED, Path(tmp) / "measured.yaml")
            b = we.energy_per_window_mj("ESP32-S3", 0.033, 1.0, 1.0, power_source="measured", measured_path=path)
        self.assertAlmostEqual(a.energy_mj, b.energy_mj, places=12)
        self.assertEqual(b.energy_source, "estimated")
        self.assertTrue(any("datasheet" in line for line in b.power_provenance))

    def test_measured_samples_are_used(self):
        """With active and listen samples, S <= L uses only measured power."""
        with tempfile.TemporaryDirectory() as tmp0:
            data = yaml.safe_load(empty_measured(ee.DEFAULT_MEASURED, Path(tmp0) / "m.yaml").read_text())
        data["boards"]["esp32s3"]["states"]["inference"] = [{"power_w_mean": 0.30, "power_resolution_w": 0.001}]
        data["boards"]["esp32s3"]["states"]["listen"] = [{"power_w_mean": 0.20, "power_resolution_w": 0.001}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "measured.yaml"
            path.write_text(yaml.safe_dump(data))
            got = we.energy_per_window_mj("ESP32-S3", 0.033, 1.0, 1.0, power_source="measured", measured_path=path)
            prep = yaml.safe_load(ee.DEFAULT_PREPROCESSING.read_text())
            frame, hop = prep["boards"]["esp32s3"]["threads_1"]["frame_s"], prep["hop_s"]
            t, duty = frame + 0.033, frame / hop
            want_low = 0.299 * t + (0.199 + duty * (0.299 - 0.199)) * (1.0 - t)
            self.assertAlmostEqual(got.energy_mj_low, want_low * 1e3, places=9)
            self.assertEqual(got.energy_source, "measured")
            # S > L also needs P_sleep, which is never measured, so the result is an estimate.
            longer = we.energy_per_window_mj("ESP32-S3", 0.033, 1.0, 2.0, power_source="measured", measured_path=path)
            self.assertEqual(longer.energy_source, "estimated")


if __name__ == "__main__":
    unittest.main()
