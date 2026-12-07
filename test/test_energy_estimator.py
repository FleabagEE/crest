# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for the energy estimator and board power parameters."""

import math
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
ENERGY_DIR = ROOT_DIR / "analysis_scripts" / "energy"
if str(ENERGY_DIR) not in sys.path:
    sys.path.insert(0, str(ENERGY_DIR))

import estimate_energy as ee  # noqa: E402

POWER = {
    "rp2040": ee.BoardPower(active={1: (0.05, 0.4)}, listen=(0.04, 0.4), sleep=(0.004, 0.16)),
    "rpi4": ee.BoardPower(active={1: (3.6, 5.1), 4: (6.4, 7.3)}, listen=(2.7, 2.9), sleep=(2.7, 2.9)),
}


def _pair(model="m", board="rp2040", threads=1, window=1.0, t=0.1, status="ok", acc=0.7):
    """Build a Pair with defaults."""
    return ee.Pair(model=model, board=board, threads=threads, window_s=window, latency_s=t, status=status,
                   val_acc=acc, val_macro_f1=acc)


class EnergyModelTests(unittest.TestCase):
    """Tests covering the per-inference energy formula."""

    def test_formula_branches(self):
        # S <= L listens for the rest of the stride; S > L listens for L and sleeps the remainder.
        """Validate both branches of the energy model."""
        self.assertAlmostEqual(ee.energy_per_inference(0.2, 1.0, 1.0, 2.0, 1.0, 0.1), 2.0 * 0.2 + 1.0 * 0.8)
        self.assertAlmostEqual(ee.energy_per_inference(0.2, 2.0, 1.0, 2.0, 1.0, 0.1), 2.0 * 0.2 + 1.0 * 0.8)
        self.assertAlmostEqual(ee.energy_per_inference(0.5, 1.0, 4.0, 2.0, 1.0, 0.1), 2.0 * 0.5 + 1.0 * 1.0 + 0.1 * 2.5)
        with self.assertRaises(ValueError):
            ee.energy_per_inference(1.5, 1.0, 1.0, 1, 1, 1)
        # t <= S but t > S - L: compute overlaps the next window's listening (no longer infeasible).
        self.assertAlmostEqual(ee.energy_per_inference(1.5, 1.0, 2.0, 2.0, 1.0, 0.1, 0.01),
                               2.0 * 1.5 + 1.0 * (1.0 - 0.5) + 0.01 * 0.5 + 0.1 * 0.0)

    def test_estimate_feasibility_and_bounds(self):
        # Window mismatch, bad status and slow pairs are excluded; feasible pairs get low/high energy and E/S power.
        """Validate estimate()."""
        self.assertFalse(ee.estimate(_pair(window=2.0), 1.0, 1.0, POWER).applicable)
        self.assertEqual(ee.estimate(_pair(status="infeasible:arena"), 1.0, 1.0, POWER).reason,
                         "status infeasible:arena")
        self.assertEqual(ee.estimate(_pair(t=1.2), 1.0, 1.0, POWER).reason, "too slow (t > S)")
        overlap = ee.estimate(_pair(t=1.2), 1.0, 2.0, POWER)  # t > S - L: overlap, feasible
        self.assertTrue(overlap.feasible)
        ok = ee.estimate(_pair(board="rpi4", threads=4, t=0.01), 1.0, 2.0, POWER)
        self.assertTrue(ok.feasible)
        self.assertAlmostEqual(ok.energy_j["low"], 6.4 * 0.01 + 2.7 * 1.0 + 2.7 * 0.99)
        self.assertAlmostEqual(ok.energy_j["high"], 7.3 * 0.01 + 2.9 * 1.0 + 2.9 * 0.99)
        self.assertAlmostEqual(ok.avg_power_w["low"], ok.energy_j["low"] / 2.0)


class ResponseLimitTests(unittest.TestCase):
    """Tests covering the maximum response latency R."""

    def test_response_limit(self):
        # R excludes pairs with t > R independently of the stride; None means no limit; t == R is allowed.
        """Validate the response-latency limit."""
        self.assertTrue(ee.estimate(_pair(t=0.3), 1.0, 1.0, POWER).feasible)
        limited = ee.estimate(_pair(t=0.3), 1.0, 1.0, POWER, max_response_s=0.2)
        self.assertEqual((limited.feasible, limited.reason, limited.max_response_s), (False, "too slow (t > R)", 0.2))
        self.assertTrue(ee.estimate(_pair(t=0.2), 1.0, 1.0, POWER, max_response_s=0.2).feasible)
        self.assertEqual(ee.estimate(_pair(t=1.5), 1.0, 1.0, POWER, max_response_s=0.2).reason, "too slow (t > S)")

    def test_response_summary_switches_winner(self):
        # When R excludes the MCU, the summary shows the Pi; when low/high power disagree it shows both.
        """Validate response_summary()."""
        pairs = [_pair(model="mcu", t=0.5, acc=0.68), _pair(model="pi", board="rpi4", threads=4, t=0.001, acc=0.68)]
        estimates = [ee.estimate(p, 1.0, 1.0, POWER, r) for r in (None, 0.2) for p in pairs]
        table = ee.response_summary(estimates, [(1.0, 1.0)], [None, 0.2], [0.67, 0.99])
        rows = table.splitlines()[2:]
        self.assertIn("| no limit | mcu @ RP2040 | none feasible |", rows[0])
        self.assertIn("| 200 ms | pi @ Pi 4T | none feasible |", rows[1])
        self.assertEqual(ee._parse_response("none"), None)
        self.assertEqual(ee._parse_response("0.5"), 0.5)


class DesignTests(unittest.TestCase):
    """Tests covering the streaming and naive preprocessing designs."""

    PREP = (0.010, {
        ("rp2040", 1): ee.Preprocessing(frame_s=0.004, window_s={1.0: 0.4, 2.0: 0.8}),
        ("rpi4", 4): ee.Preprocessing(frame_s=0.012, window_s={1.0: 0.01}),
    })

    def test_streaming_adds_last_frame_and_listen_duty(self):
        # Streaming: t = frame + inference; listening power rises by duty * (P_active - P_listen).
        """Validate the streaming design."""
        e = ee.estimate(_pair(t=0.1), 1.0, 1.0, POWER, design="streaming", preprocessing=self.PREP)
        self.assertTrue(e.feasible)
        self.assertAlmostEqual(e.active_s, 0.104)
        self.assertAlmostEqual(e.duty, 0.4)
        listen_low = 0.04 + 0.4 * (0.05 - 0.04)
        self.assertAlmostEqual(e.energy_j["low"], 0.05 * 0.104 + listen_low * (1.0 - 0.104))
        limited = ee.estimate(_pair(t=0.1), 1.0, 1.0, POWER, 0.1, design="streaming", preprocessing=self.PREP)
        self.assertEqual(limited.reason, "too slow (t > R)")
        slow = ee.estimate(_pair(board="rpi4", threads=4, t=0.001), 1.0, 1.0, POWER, design="streaming",
                           preprocessing=self.PREP)
        self.assertEqual(slow.reason, "cannot stream (frame time > hop)")

    def test_naive_adds_whole_window_and_requires_timing(self):
        # Naive: t = whole-window preprocessing + inference; missing timings exclude the pair explicitly.
        """Validate the naive design."""
        e = ee.estimate(_pair(t=0.1, window=2.0), 2.0, 2.0, POWER, design="naive", preprocessing=self.PREP)
        self.assertAlmostEqual(e.active_s, 0.9)
        self.assertAlmostEqual(e.energy_j["high"], 0.4 * 0.9 + 0.4 * (2.0 - 0.9))
        self.assertEqual(ee.estimate(_pair(t=0.7), 1.0, 1.0, POWER, design="naive", preprocessing=self.PREP).reason,
                         "too slow (t > S)")
        missing = ee.estimate(_pair(board="rpi4", threads=1, t=0.001), 1.0, 1.0, POWER, design="naive",
                              preprocessing=self.PREP)
        self.assertEqual(missing.reason, "no preprocessing timing")
        no_window = ee.estimate(_pair(board="rpi4", threads=4, t=0.001, window=2.0), 2.0, 2.0, POWER, design="naive",
                                preprocessing=self.PREP)
        self.assertEqual(no_window.reason, "no 2 s window preprocessing timing")

    def test_load_preprocessing_skips_pending(self):
        # Pending (unmeasured) entries are left out instead of being treated as zero.
        """Validate load_preprocessing()."""
        hop, table = ee.load_preprocessing()
        self.assertEqual(hop, 0.010)
        self.assertIn(("rp2040", 1), table)
        # NAS v1 front end (2026-11-27); the old value 0.930424 is kept under `legacy`, which the loader ignores.
        self.assertAlmostEqual(table[("rp2040", 1)].window_s[2.0], 0.944239)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.yaml"
            path.write_text("hop_s: 0.01\nboards:\n  rpi4:\n    threads_1:\n      pending: true\n")
            self.assertEqual(ee.load_preprocessing(path), (0.01, {}))


class SelectionTests(unittest.TestCase):
    """Tests covering winner/runner-up selection."""

    def test_select_orders_by_energy_and_filters_accuracy(self):
        # Pairs below the accuracy floor or without accuracy are dropped; the rest sort by energy for the bound.
        """Validate select()."""
        estimates = [
            ee.estimate(_pair(model="cheap_inaccurate", t=0.01, acc=0.60), 1.0, 1.0, POWER),
            ee.estimate(_pair(model="no_acc", t=0.01, acc=None), 1.0, 1.0, POWER),
            ee.estimate(_pair(model="mcu", t=0.5, acc=0.68), 1.0, 1.0, POWER),
            ee.estimate(_pair(model="pi", board="rpi4", threads=4, t=0.001, acc=0.70), 1.0, 1.0, POWER),
        ]
        ranked = ee.select(estimates, 0.67, "high")
        self.assertEqual([e.pair.model for e in ranked], ["mcu", "pi"])
        self.assertEqual(ee.select(estimates, 0.69, "low")[0].pair.model, "pi")
        self.assertEqual(ee.select(estimates, 0.99, "low"), [])


class PowerFileTests(unittest.TestCase):
    """Tests covering board_power.yaml consistency."""

    def setUp(self):
        """Load the YAML once."""
        self.data = yaml.safe_load((ENERGY_DIR / "board_power.yaml").read_text(encoding="utf-8"))

    def test_every_value_has_source_and_confidence(self):
        # Each watt range must carry its provenance so estimates stay auditable.
        """Validate sources and confidence notes."""
        boards = self.data["boards"]
        pi = boards["rpi4"]
        for node in (pi["P_active"]["threads_1"], pi["P_active"]["threads_4"], pi["P_listen"]):
            self.assertIn("low_source", node)
            self.assertIn("high_source", node)
            self.assertIn("confidence", node)
        self.assertEqual(pi["P_sleep"]["same_as"], "P_listen")
        rp = boards["rp2040"]
        self.assertIn("ESTIMATE", rp["description"])
        for key in ("P_active", "P_listen", "P_sleep"):
            self.assertIn("confidence", rp[key])
        for name, component in rp["components"].items():
            self.assertIn("source", component, name)
        self.assertIn("one-time", rp["components"]["nina_w102"]["uncertainty_note"].lower())
        esp = boards["esp32s3"]
        self.assertIn("ESTIMATE", esp["description"])
        for key in ("P_active", "P_listen", "P_sleep"):
            self.assertIn("low_source", esp[key])
            self.assertIn("high_source", esp[key])
            self.assertIn("confidence", esp[key])

    def test_rp2040_totals_match_components(self):
        # The stated RP2040 board watts must equal 3.3 V * sum(component mA) / efficiency for each bound.
        """Recompute RP2040 totals from the component table."""
        rp = self.data["boards"]["rp2040"]
        volts = rp["rail_voltage"]
        eff = rp["buck_efficiency"]
        for state, key in (("active", "P_active"), ("listen", "P_listen"), ("sleep", "P_sleep")):
            for i in (0, 1):
                current_ma = sum(c[state][i] for c in rp["components"].values())
                expected = volts * current_ma / 1000.0 / eff[i]
                self.assertTrue(math.isclose(rp[key]["watts"][i], expected, abs_tol=5e-4), (state, i, expected))

    def test_load_power_pi_sleep_equals_listen(self):
        # The Pi has no board sleep, so P_sleep must resolve to P_listen; ranges are ordered.
        """Validate load_power()."""
        power = ee.load_power()
        self.assertEqual(power["rpi4"].sleep, power["rpi4"].listen)
        self.assertEqual(set(power["rpi4"].active), {1, 4})
        self.assertEqual(power["rp2040"].active_for(4), power["rp2040"].active[1])
        for board in power.values():
            for low, high in [*board.active.values(), board.listen, board.sleep]:
                self.assertLessEqual(low, high)


class CsvLoadingTests(unittest.TestCase):
    """Tests covering summary CSV loading."""

    def test_load_pairs(self):
        # RP2040 rows (no threads column) count as 1 thread; board names map to power keys; blanks become None.
        """Validate load_pairs()."""
        with tempfile.TemporaryDirectory() as tmp:
            rp = Path(tmp) / "rp.csv"
            rp.write_text("model,board,stride_s,median_us,status,val_acc,val_macro_f1\n"
                          "a,nano_rp2040_connect,1.0,179197.0,ok,0.646,0.658\n"
                          "b,nano_rp2040_connect,2.0,,infeasible:arena,,\n")
            pi = Path(tmp) / "pi.csv"
            pi.write_text("model,board,stride_s,median_us,status,val_acc,val_macro_f1,threads,xnnpack\n"
                          "a,rpi4,1.0,174.0,ok,0.646,0.658,4,default\n")
            pairs = ee.load_pairs([rp, pi])
        self.assertEqual([(p.board, p.threads) for p in pairs], [("rp2040", 1), ("rp2040", 1), ("rpi4", 4)])
        self.assertAlmostEqual(pairs[0].latency_s, 0.179197)
        self.assertIsNone(pairs[1].latency_s)
        self.assertIsNone(pairs[1].val_acc)
        self.assertEqual(pairs[2].xnnpack, "default")


class OverlapEnergyTests(unittest.TestCase):
    """S > L with compute overlapping the next window's listening (half_L: L = 0.5 s, S = 1.0 s)."""

    def old_formula(self, t, L, S, pa, pl, ps):
        """The formula before 2026-12-06 (no overlap allowed)."""
        return pa * t + pl * (S - t) if S <= L else pa * t + pl * L + ps * (S - L - t)

    def test_identical_to_the_old_formula_without_overlap(self):
        import itertools
        for t, L, S in itertools.product((0.0, 0.01, 0.2, 0.49), (0.5, 1.0, 2.0), (0.5, 1.0, 2.0)):
            if t > S or (S > L and t > S - L):
                continue
            with self.subTest(t=t, L=L, S=S):
                self.assertEqual(ee.energy_per_inference(t, L, S, 0.44, 0.30, 0.016, 0.00928),
                                 self.old_formula(t, L, S, 0.44, 0.30, 0.016))

    def test_overlap_formula_and_continuity(self):
        pa, pl, ps, pm = 0.44, 0.31, 0.016, 0.00928
        L, S = 0.5, 1.0
        for t in (0.6, 0.75, 1.0):
            o = t - (S - L)
            self.assertAlmostEqual(ee.energy_per_inference(t, L, S, pa, pl, ps, pm), pa * t + pl * (L - o) + pm * o)
        eps = 1e-9
        self.assertAlmostEqual(ee.energy_per_inference(0.5 - eps, L, S, pa, pl, ps, pm),
                               ee.energy_per_inference(0.5 + eps, L, S, pa, pl, ps, pm), places=7)
        with self.assertRaises(ValueError):
            ee.energy_per_inference(1.01, L, S, pa, pl, ps, pm)  # t > S is still infeasible

    def test_mic_power_per_board(self):
        power = ee.load_power()
        self.assertEqual(power["esp32s3"].mic, (0.00928, 0.00928))
        self.assertAlmostEqual(power["rp2040"].mic[0], 0.65e-3 * 3.3 / 0.90)
        self.assertAlmostEqual(power["rp2040"].mic[1], 0.65e-3 * 3.3 / 0.80)
        self.assertEqual(power["rpi4"].mic, (0.0, 0.0))
        _, provenance = ee.apply_measured(power)
        self.assertIn("esp32s3.mic: measured (INA228: listen - idle_mic_off, 9.28 mW)", provenance)
        self.assertTrue(any(p.startswith("rpi4.mic: none") for p in provenance))


if __name__ == "__main__":
    unittest.main()


class MeasuredBlockTests(unittest.TestCase):
    """board_power_measured.yaml P_* blocks (record_power_measurement.py --summarize)."""

    def _write(self, tmp, boards):
        path = Path(tmp) / "measured.yaml"
        path.write_text(yaml.safe_dump({"schema_version": 1, "boards": boards}))
        return path

    def test_blocks_are_used_and_unmeasured_blocks_ignored(self):
        power = ee.load_power()
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, {"esp32s3": {"states": {}, "P_active": {"watts": [0.43, 0.45], "measured": True,
                                                                             "state": "inference", "windows": 3},
                                                 "P_listen": {"watts": [0.30, 0.31], "measured": True, "state": "listen",
                                                              "windows": 3},
                                                 "P_sleep": {"watts": [0.16, 0.17], "measured": False}}})
            merged, provenance = ee.apply_measured(power, path)
        self.assertEqual(merged["esp32s3"].active[1], (0.43, 0.45))
        self.assertEqual(merged["esp32s3"].listen, (0.30, 0.31))
        self.assertEqual(merged["esp32s3"].sleep, power["esp32s3"].sleep)  # measured: false -> datasheet
        self.assertIn("esp32s3.sleep: datasheet (not measured)", provenance)

    def test_measured_sleep_block_is_used(self):
        power = ee.load_power()
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, {"esp32s3": {"states": {}, "P_sleep": {"watts": [0.01, 0.02], "measured": True,
                                                                            "state": "sleep", "windows": 2}}})
            merged, provenance = ee.apply_measured(power, path)
        self.assertEqual(merged["esp32s3"].sleep, (0.01, 0.02))
        self.assertTrue(any(p.startswith("esp32s3.sleep: measured block") for p in provenance))

    def test_summarize_builds_offset_corrected_blocks(self):
        sys.path.insert(0, str(ENERGY_DIR))
        import record_power_measurement as rpm
        windows = [{"power_w_mean": 0.30, "power_w_std": 0.001, "power_resolution_w": 2.6e-5, "n": 100, "seconds": 60.0,
                    "rate_hz": 47.0}, {"power_w_mean": 0.31, "power_w_std": 0.001, "power_resolution_w": 2.6e-5,
                                       "n": 100, "seconds": 60.0, "rate_hz": 47.0}]
        block = rpm.block_from_windows(windows, "listen", -0.0003, "test")
        self.assertAlmostEqual(block["mean_w"], 0.3053, places=6)
        self.assertAlmostEqual(block["watts"][0], 0.3003 - 2.6e-5, places=6)
        self.assertAlmostEqual(block["watts"][1], 0.3103 + 2.6e-5, places=6)
        self.assertEqual((block["duration_s"], block["samples"], block["windows"]), (120.0, 200, 2))
        self.assertGreater(block["std_w"], 0.005)  # includes the spread between the window means
