# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the worker's latency feasibility rule (src/crest/worker_measurement.py)."""

import tempfile
import unittest
from pathlib import Path

import yaml

from crest import worker_energy as we
from crest import worker_measurement as wm

PREP = yaml.safe_load(we.estimator().DEFAULT_PREPROCESSING.read_text())


def window_ms(board, L=1, threads=1):
    """Log-mel time for a whole window from preprocessing.yaml, ms."""
    return PREP["boards"][board][f"threads_{threads}"]["window_s"][L] * 1e3


class LatencyRuleTests(unittest.TestCase):
    """latency_ms = whole-window log-mel + inference; pass iff latency_ms <= 1000 * S."""

    def test_valid_trial_gets_energy(self):
        """ESP32-S3, SC_5_1s-like timing: passes, energy from energy_per_window_mj()."""
        got = wm.latency_and_energy_fields("ESP32-S3", 0.032915, 1.0, 1.0)
        self.assertEqual(got["measurement_status"], "valid")
        self.assertEqual(got["measurement_failure_reason"], "")
        self.assertAlmostEqual(got["logmel_latency_ms"], window_ms("esp32s3"))
        self.assertAlmostEqual(got["inference_latency_ms"], 32.915)
        self.assertAlmostEqual(got["latency_ms"], window_ms("esp32s3") + 32.915)
        ref = we.energy_per_window_mj("ESP32-S3", 0.032915, 1.0, 1.0)
        self.assertAlmostEqual(got["energy_mj"], ref.energy_mj)
        self.assertEqual(got["energy_source"], "estimated")

    def test_too_slow_is_latency_limit_with_latency_filled(self):
        """RP2040, SC_5_1s timing: 474.6 + 663.1 ms > 1000 ms at S = 1 s."""
        got = wm.latency_and_energy_fields("RP2040", 0.663101, 1.0, 1.0)
        self.assertEqual(got["measurement_status"], "infeasible")
        self.assertEqual(got["measurement_failure_reason"], "latency_limit")
        self.assertAlmostEqual(got["latency_ms"], window_ms("rp2040") + 663.101)
        self.assertAlmostEqual(got["logmel_latency_ms"], window_ms("rp2040"))
        self.assertAlmostEqual(got["inference_latency_ms"], 663.101)
        self.assertEqual(got["energy_mj"], "")
        self.assertEqual(got["energy_source"], "")

    def test_same_timing_passes_with_longer_stride(self):
        """The same RP2040 timing passes at S = 2 s (L = 1 s) and gets an energy."""
        got = wm.latency_and_energy_fields("RP2040", 0.663101, 1.0, 2.0)
        self.assertEqual(got["measurement_status"], "valid")
        self.assertGreater(got["energy_mj"], 0.0)

    def test_energy_infeasible_is_reported_as_latency_limit(self):
        """Latency rule passes but no time to sleep (S > L, t > S - L): InfeasibleTiming -> latency_limit."""
        got = wm.latency_and_energy_fields("RP2040", 0.6, 1.0, 1.5)
        self.assertLessEqual(got["latency_ms"], 1500.0)
        self.assertEqual(got["measurement_status"], "infeasible")
        self.assertEqual(got["measurement_failure_reason"], "latency_limit")
        self.assertNotEqual(got["latency_ms"], "")
        self.assertEqual(got["energy_mj"], "")

    def test_limit_is_inclusive(self):
        """latency_ms == 1000 * S passes."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prep.yaml"
            path.write_text("hop_s: 0.01\nboards:\n  esp32s3:\n    threads_1:\n      mel_bins: 64\n"
                            "      frame_s: 0.0025\n      window_s: {1: 0.25}\n")
            got = wm.latency_and_energy_fields("ESP32-S3", 0.75, 1.0, 1.0, preprocessing_path=path)
            self.assertEqual(got["latency_ms"], 1000.0)
            self.assertEqual(got["measurement_status"], "valid")

    def test_missing_timing_is_an_error_not_zero(self):
        """No 96-mel timing: error, latency and energy left blank."""
        got = wm.latency_and_energy_fields("ESP32-S3", 0.03, 1.0, 1.0, mel_bins=96)
        self.assertEqual(got["measurement_status"], "error")
        self.assertEqual(got["measurement_failure_reason"], "missing_frontend_latency")
        self.assertEqual(got["latency_ms"], "")
        self.assertEqual(got["logmel_latency_ms"], "")
        self.assertEqual(got["energy_mj"], "")
        self.assertAlmostEqual(got["inference_latency_ms"], 30.0)

    def test_missing_window_length(self):
        """No log-mel timing for a 1.5 s window."""
        got = wm.latency_and_energy_fields("RP2040", 0.1, 1.5, 1.5)
        self.assertEqual(got["measurement_status"], "error")
        self.assertEqual(got["measurement_failure_reason"], "missing_frontend_latency")

    def test_energy_limit_keeps_the_violating_energy(self):
        """Over the request's energy limit: infeasible / energy_limit, energy and latency kept."""
        ok = wm.latency_and_energy_fields("ESP32-S3", 0.03, 1.0, 1.0)
        got = wm.latency_and_energy_fields("ESP32-S3", 0.03, 1.0, 1.0, energy_limit_mj=ok["energy_mj"] - 1.0)
        self.assertEqual((got["measurement_status"], got["measurement_failure_reason"]), ("infeasible", "energy_limit"))
        self.assertAlmostEqual(got["energy_mj"], ok["energy_mj"])
        self.assertEqual(got["energy_source"], "estimated")
        self.assertEqual(wm.latency_and_energy_fields("ESP32-S3", 0.03, 1.0, 1.0,
                                                      energy_limit_mj=ok["energy_mj"] + 1.0)["measurement_status"], "valid")

    def test_missing_energy_keeps_latency(self):
        """Latency known but no power model: error / missing_energy, latency kept, energy blank."""
        with tempfile.TemporaryDirectory() as tmp:
            power = Path(tmp) / "power.yaml"
            data = yaml.safe_load(we.estimator().DEFAULT_POWER.read_text())
            del data["boards"]["esp32s3"]
            power.write_text(yaml.safe_dump(data))
            got = wm.latency_and_energy_fields("ESP32-S3", 0.03, 1.0, 1.0, power_path=power)
            self.assertEqual((got["measurement_status"], got["measurement_failure_reason"]), ("error", "missing_energy"))
            self.assertNotEqual(got["latency_ms"], "")
            self.assertEqual(got["energy_mj"], "")

    def test_timing_is_picked_by_mel_bins(self):
        """64- and 128-mel timings are separate entries; the request's mel_bins picks one."""
        pi64 = wm.logmel_window_s("Pi4", 1.0, mel_bins=64)
        pi128 = wm.logmel_window_s("Pi4", 1.0, mel_bins=128)
        self.assertAlmostEqual(pi64 * 1e3, PREP["boards"]["rpi4"]["threads_1"]["window_s"][1] * 1e3)
        self.assertAlmostEqual(pi128 * 1e3, PREP["boards"]["rpi4"]["threads_1_mel128"]["window_s"][1] * 1e3)
        self.assertGreater(pi128, pi64)
        got = wm.latency_and_energy_fields("Pi4", 0.001, 1.0, 1.0, mel_bins=128)
        self.assertAlmostEqual(got["logmel_latency_ms"], pi128 * 1e3)
        self.assertEqual(got["measurement_status"], "valid")

    def test_128_mel_rp2040_uses_its_own_timing(self):
        """128-mel RP2040 (measured 2026-12-03, replacement board): its own timing, never the 64-mel number."""
        rp128 = PREP["boards"]["rp2040"]["threads_1_mel128"]
        self.assertEqual(rp128["mel_bins"], 128)
        self.assertNotIn("pending", rp128)
        got = wm.latency_and_energy_fields("RP2040", 0.3, 1.0, 1.0, mel_bins=128)
        self.assertEqual(got["logmel_latency_ms"], round(rp128["window_s"][1] * 1e3, 3))
        self.assertAlmostEqual(got["logmel_latency_ms"], 493.603)
        self.assertNotAlmostEqual(got["logmel_latency_ms"], wm.logmel_window_s("RP2040", 1.0) * 1e3, places=1)
        self.assertEqual(got["measurement_status"], "valid")  # 493.6 + 300 ms <= 1000 ms
        self.assertAlmostEqual(wm.logmel_window_s("ESP32-S3", 1.0, mel_bins=128) * 1e3, 69.147)

    def test_estimator_loader_filters_by_mel(self):
        """The estimator's default stays 64-mel; 128 returns only 128-mel entries."""
        ee = we.estimator()
        _, t64 = ee.load_preprocessing()
        _, t128 = ee.load_preprocessing(mel_bins=128)
        self.assertAlmostEqual(t64[("rpi4", 1)].window_s[1.0], PREP["boards"]["rpi4"]["threads_1"]["window_s"][1])
        self.assertAlmostEqual(t128[("rpi4", 1)].window_s[1.0],
                               PREP["boards"]["rpi4"]["threads_1_mel128"]["window_s"][1])
        self.assertNotIn(("rpi4", 4), t128)

    def test_window_lookup(self):
        """logmel_window_s reads window_s[L] for the board and threads."""
        self.assertAlmostEqual(wm.logmel_window_s("RP2040", 1.0) * 1e3, window_ms("rp2040"))
        self.assertAlmostEqual(wm.logmel_window_s("Pi4", 1.0) * 1e3, window_ms("rpi4"))
        with self.assertRaises(we.MissingLogmelTiming):
            wm.logmel_window_s("RP2040", 1.0, threads=4)
        # The Pi's 4-thread entry is pending for the NAS v1 front end.
        with self.assertRaises(we.MissingLogmelTiming):
            wm.logmel_window_s("Pi4", 1.0, threads=4)


class RoundingTests(unittest.TestCase):
    """report.csv latency columns: 3 decimals, latency = written log-mel + written inference."""

    def test_float_noise_is_rounded(self):
        got = wm.latency_and_energy_fields("ESP32-S3", 0.28930400000000003, 1.0, 1.0, mel_bins=128)
        self.assertEqual(got["inference_latency_ms"], 289.304)
        self.assertEqual(got["logmel_latency_ms"], 69.147)
        self.assertEqual(got["latency_ms"], round(69.147 + 289.304, 3))
        self.assertEqual(repr(got["latency_ms"]), "358.451")

    def test_four_decimal_logmel_and_exact_sum(self):
        """The Pi's 10.0614 ms log-mel is written as 10.061; the sum of the written parts is exact."""
        got = wm.latency_and_energy_fields("Pi4", 0.0051234567, 1.0, 1.0)
        self.assertEqual((got["logmel_latency_ms"], got["inference_latency_ms"]), (10.061, 5.123))
        self.assertEqual(got["latency_ms"], round(10.061 + 5.123, 3))
        self.assertAlmostEqual(got["details"]["latency_ms_unrounded"], 10.0614 + 5.1234567, places=9)

    def test_limit_uses_the_unrounded_latency(self):
        """0.0004 ms over the stride is still infeasible even though it rounds to the limit."""
        t = 1.0 - 0.064692 + 0.0000004
        got = wm.latency_and_energy_fields("ESP32-S3", t, 1.0, 1.0)
        self.assertEqual((got["measurement_status"], got["measurement_failure_reason"]), ("infeasible", "latency_limit"))
        self.assertEqual(got["latency_ms"], 1000.0)

    def test_energy_uses_the_unrounded_inference_time(self):
        t = 0.0329094
        got = wm.latency_and_energy_fields("ESP32-S3", t, 1.0, 1.0)
        self.assertAlmostEqual(got["energy_mj"], we.energy_per_window_mj("ESP32-S3", t, 1.0, 1.0).energy_mj, places=12)


if __name__ == "__main__":
    unittest.main()
