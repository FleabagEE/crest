# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Mock-board tests of the NAS hardware worker against the host's own protocol.

Needs a checkout (or ``git archive``) of the course repo's ``crest_integration``
branch: ``CREST_NAS_REPO`` (with ``nas/protocol.py`` and
``deployment/sample_64/``). A small host simulator publishes rows the way
``deployment/sample_64/publish.py`` does, using the host's ``Report``.
"""

import json
import os
import re
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path

import yaml

from crest import hil_backends as hb
from crest import hil_worker as hw
from crest import nas_protocol
from crest.worker_results import DISCARDED_REPLACED, DISCARDED_STALE, WRITTEN

ROOT = Path(__file__).resolve().parents[1]
NAS_REPO = Path(os.environ.get("CREST_NAS_REPO", "/nonexistent"))
SAMPLE = NAS_REPO / "deployment" / "sample_64"
HAVE_NAS = (NAS_REPO / "nas" / "protocol.py").exists() and (SAMPLE / "trial_001_config.json").exists()


class Host:
    """Minimal host side: publish, time out, restart and finalize rows like publish.py."""

    def __init__(self, folder: Path, protocol):
        self.folder, self.p = folder, protocol
        self.run_id = str(uuid.uuid4())
        folder.mkdir(parents=True, exist_ok=True)
        config = yaml.safe_load((SAMPLE / "config.txt").read_text())
        config["run_id"] = self.run_id
        (folder / "config.txt").write_text(yaml.safe_dump(config, sort_keys=False))
        (folder / "features_64").mkdir()
        shutil.copyfile(SAMPLE / "features_64" / "manifest.json", folder / "features_64" / "manifest.json")
        with (SAMPLE / "report.csv").open(newline="") as handle:
            import csv
            self.template = next(csv.DictReader(handle))
        self.report = protocol.Report(folder, self.run_id)

    def rows(self):
        return self.report.read()

    def publish(self, number: int, platform: str, sample_trial: int = 1, attempt: str = None, write_files=True):
        """New active/pending row, then the dummy model and JSON (the host's order)."""
        attempt = attempt or str(uuid.uuid4())
        request = json.loads((SAMPLE / f"trial_{sample_trial:03}_config.json").read_text())
        request.update(run_id=self.run_id, trial_num=number, attempt_id=attempt, platform=platform)
        row = {**self.template, **self.p.fields(dict(
            run_id=self.run_id, trial_num=number, attempt_id=attempt, platform=platform, study_id=platform,
            model_hash=request["dummy_sha256"]))}
        self.report.change(number, None, row)
        if write_files:
            self.write_files(number, request, sample_trial)
        return row, request

    def write_files(self, number, request, sample_trial=1):
        base = f"trial_{number:03}"
        shutil.copyfile(SAMPLE / f"trial_{sample_trial:03}_dummy.tflite", self.folder / f"{base}_dummy.tflite")
        self.p.write_json(self.folder / f"{base}_config.json", request)

    def timeout(self, row):
        """The host's own timeout write (Report.wait after its deadline)."""
        return self.report.measurement(row, dict(measurement_status="error", measurement_failure_reason="timeout"))

    def restart(self, number, platform, sample_trial=1):
        """Resume: same trial number, new attempt ID, fresh pending row and files."""
        current = self.rows()[number - 1]
        attempt = str(uuid.uuid4())
        request = json.loads((SAMPLE / f"trial_{sample_trial:03}_config.json").read_text())
        request.update(run_id=self.run_id, trial_num=number, attempt_id=attempt, platform=platform)
        hw_blank = {k: "" for k in self.p.HW}
        new = {**current, **hw_blank, "measurement_status": "pending", "attempt_id": attempt,
               "restart_count": str(int(current["restart_count"] or 0) + 1)}
        self.report.change(number, current, new)
        self.write_files(number, request, sample_trial)
        return new

    def finalize(self, number):
        current = self.rows()[number - 1]
        final = {**current, **self.p.fields(dict(trial_status="finalized", training_status="error",
                                                 training_failure_reason="measurement_only_sample"))}
        self.report.change(number, current, final)


@unittest.skipUnless(HAVE_NAS, "needs CREST_NAS_REPO (crest_integration checkout with deployment/sample_64)")
class WorkerMockTests(unittest.TestCase):
    """Valid, infeasible (latency, RAM), error, timeout + late result, restart."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = nas_protocol.load_protocol(NAS_REPO / "nas" / "protocol.py")
        self.host = Host(Path(self.tmp.name) / "run", self.p)
        self.script = {}
        self.hook = None
        self.mock = hb.MockBackend(self.script, on_measure=lambda trial: self.hook and self.hook(trial))
        self.present = {"RP2040": True, "ESP32-S3": True}
        self.worker = hw.Worker(self.host.folder, self.p, {p: self.mock for p in hw.PLATFORMS},
                                Path(self.tmp.name) / "work", runs=10, warmup=3,
                                board_present=lambda platform: self.present.get(platform, True),
                                recover_wait_s=0.2, recover_poll_s=0.05)

    def tearDown(self):
        self.tmp.cleanup()

    def row(self, number):
        return self.host.rows()[number - 1]

    def test_schema_is_the_hosts(self):
        """The worker writes only the host's hardware columns."""
        self.assertEqual(self.p.HW[0], "measurement_status")
        self.assertIn("energy_source", self.p.HW)
        fields, _ = hw.hardware_fields(hb.BoardResult("error", "connection_error"), None, 1.0)
        self.assertEqual(set(fields), set(self.p.HW))

    def test_scenarios_in_one_run(self):
        """Six trials in one run folder, in the host's order, each finalized before the next."""
        # 1. valid (ESP32-S3: 64.7 ms log-mel + 30 ms); measured ESP32 power by default, S = L -> "measured"
        self.script["trial:1"] = {"inference_ms": 30.0}
        self.host.publish(1, "ESP32-S3", sample_trial=2)
        self.assertEqual(self.worker.poll_once().outcome, WRITTEN)
        r = self.row(1)
        self.assertEqual((r["measurement_status"], r["RAM_pass"], r["energy_source"]), ("valid", "1", "measured"))
        self.assertAlmostEqual(float(r["latency_ms"]), float(r["logmel_latency_ms"]) + 30.0, places=6)
        self.assertGreater(float(r["energy_mj"]), 0)
        self.assertTrue(self.p.feasible(r, yaml.safe_load((self.host.folder / "config.txt").read_text())["settings"]))
        self.host.finalize(1)

        # 2. infeasible: latency (RP2040: 474.6 + 700 ms > 1000 ms); latency fields still filled
        self.script["trial:2"] = {"inference_ms": 700.0}
        self.host.publish(2, "RP2040")
        self.assertEqual(self.worker.poll_once().outcome, WRITTEN)
        r = self.row(2)
        self.assertEqual((r["measurement_status"], r["measurement_failure_reason"], r["RAM_pass"]),
                         ("infeasible", "latency_limit", "1"))
        self.assertGreater(float(r["latency_ms"]), 1000.0)
        self.assertEqual(r["energy_mj"], "")
        self.host.finalize(2)

        # 3. infeasible: RAM
        self.script["trial:3"] = {"ram_pass": False, "flash_bytes": 400000}
        self.host.publish(3, "RP2040")
        self.worker.poll_once()
        r = self.row(3)
        self.assertEqual((r["measurement_status"], r["measurement_failure_reason"], r["RAM_pass"], r["latency_ms"]),
                         ("infeasible", "ram_limit", "0", ""))
        self.host.finalize(3)

        # 4. error (board disconnected)
        self.script["trial:4"] = {"error": "connection_error"}
        self.host.publish(4, "ESP32-S3", sample_trial=2)
        self.worker.poll_once()
        r = self.row(4)
        self.assertEqual((r["measurement_status"], r["measurement_failure_reason"], r["RAM_pass"], r["energy_mj"]),
                         ("error", "connection_error", "", ""))
        self.host.finalize(4)

        # 5. host times out while the worker measures; the late result is discarded
        row5, _ = self.host.publish(5, "Pi4", sample_trial=3)
        self.script["trial:5"] = {"inference_ms": 1.0}
        self.hook = lambda trial: self.host.timeout(row5) if trial.trial_num == 5 else None
        self.assertEqual(self.worker.poll_once().outcome, DISCARDED_STALE)
        r = self.row(5)
        self.assertEqual((r["measurement_status"], r["measurement_failure_reason"], r["latency_ms"]),
                         ("error", "timeout", ""))
        self.assertIsNone(self.worker.poll_once())  # terminal: nothing to do
        self.host.finalize(5)

        # 6. restart with a new attempt ID mid-measurement: old result discarded, new attempt measured
        row6, _ = self.host.publish(6, "ESP32-S3", sample_trial=2)
        self.script["trial:6"] = {"inference_ms": 40.0}
        restarted = {}
        self.hook = lambda trial: restarted.setdefault("row", self.host.restart(6, "ESP32-S3", sample_trial=2)) \
            if trial.attempt_id == row6["attempt_id"] else None
        self.assertEqual(self.worker.poll_once().outcome, DISCARDED_REPLACED)
        self.assertEqual(self.row(6)["measurement_status"], "pending")
        self.assertEqual(self.worker.poll_once().outcome, WRITTEN)
        r = self.row(6)
        self.assertEqual((r["attempt_id"], r["measurement_status"], r["restart_count"]),
                         (restarted["row"]["attempt_id"], "valid", "1"))
        self.assertEqual([t.attempt_id for t in self.mock.calls[-2:]], [row6["attempt_id"], r["attempt_id"]])
        self.host.finalize(6)

        # Earlier rows were never touched again; every row has a terminal status.
        statuses = [x["measurement_status"] for x in self.host.rows()]
        self.assertEqual(statuses, ["valid", "infeasible", "infeasible", "error", "error", "valid"])
        events = [json.loads(line)["event"] for line in self.worker.journal.read_text().splitlines()]
        self.assertEqual(events.count("measure_done"), 7)

    def test_waits_for_files_and_matching_identity(self):
        """No benchmark until the JSON/model exist and agree with the row."""
        self.script["default"] = {"inference_ms": 30.0}
        row, request = self.host.publish(1, "ESP32-S3", sample_trial=2, write_files=False)
        self.assertIsNone(self.worker.poll_once())  # files missing
        stale = dict(request, attempt_id="old-attempt")
        self.host.write_files(1, stale, sample_trial=2)
        self.assertIsNone(self.worker.poll_once())  # attempt mismatch
        self.host.write_files(1, request, sample_trial=2)
        (self.host.folder / "trial_001_dummy.tflite").write_bytes(b"partial")
        self.assertIsNone(self.worker.poll_once())  # hash mismatch (partial sync)
        self.assertEqual(self.mock.calls, [])
        self.host.write_files(1, request, sample_trial=2)
        self.assertEqual(self.worker.poll_once().outcome, WRITTEN)
        self.assertEqual(len(self.mock.calls), 1)
        self.assertIsNone(self.worker.poll_once())  # measured once only

    def test_identity_includes_mel_bins_architecture_and_json_hash(self):
        """mel_bins and architecture_id must match; the file hash must equal the JSON dummy_sha256 too."""
        self.script["default"] = {"inference_ms": 30.0}
        row, request = self.host.publish(1, "ESP32-S3", sample_trial=2, write_files=False)
        for field, value in (("mel_bins", 128), ("architecture_id", "other-architecture"), ("dummy_sha256", "0" * 64)):
            self.host.write_files(1, dict(request, **{field: value}), sample_trial=2)
            self.assertIsNone(self.worker.poll_once(), field)
        self.assertEqual(self.mock.calls, [])
        self.host.write_files(1, request, sample_trial=2)
        self.assertEqual(self.worker.poll_once().outcome, WRITTEN)

    def test_board_that_does_not_come_back_is_quarantined(self):
        """Guard 2: after a failure the board must reappear; if not, no dispatch + alert, until it is back."""
        self.script["trial:1"] = {"error": "inference_error"}
        self.host.publish(1, "ESP32-S3", sample_trial=2)
        self.present["ESP32-S3"] = False
        with self.assertLogs("crest.hil_worker", level="ERROR") as logs:
            self.worker.poll_once()
        self.assertIn("ALERT", logs.output[0])
        self.assertIn("ESP32-S3", self.worker.quarantined)
        self.host.finalize(1)
        self.script["trial:2"] = {"inference_ms": 30.0}
        self.host.publish(2, "ESP32-S3", sample_trial=2)
        calls = len(self.mock.calls)
        self.worker.poll_once()
        r = self.row(2)
        self.assertEqual((r["measurement_status"], r["measurement_failure_reason"]), ("error", "connection_error"))
        self.assertEqual(len(self.mock.calls), calls)  # not dispatched
        self.host.finalize(2)
        self.present["ESP32-S3"] = True  # replugged
        self.script["trial:3"] = {"inference_ms": 30.0}
        self.host.publish(3, "ESP32-S3", sample_trial=2)
        self.worker.poll_once()
        self.assertEqual(self.row(3)["measurement_status"], "valid")
        self.assertNotIn("ESP32-S3", self.worker.quarantined)
        events = [json.loads(l)["event"] for l in self.worker.journal.read_text().splitlines()]
        self.assertIn("ALERT_board_unavailable", events)
        self.assertIn("board_released", events)

    def test_board_that_comes_back_is_not_quarantined(self):
        self.script["default"] = {"error": "device_timeout"}
        self.host.publish(1, "RP2040")
        self.worker.poll_once()
        self.assertEqual(self.worker.quarantined, {})
        self.assertIn("board_recovered_after_failure", self.worker.journal.read_text())

    def test_proxy_study_is_not_measured(self):
        """HIL_write.md: only settings.environment.measurement == HIL studies are measured."""
        self.script["default"] = {"inference_ms": 30.0}
        config = yaml.safe_load((self.host.folder / "config.txt").read_text())
        config["settings"]["environment"]["measurement"] = "proxy"
        (self.host.folder / "config.txt").write_text(yaml.safe_dump(config, sort_keys=False))
        self.host.publish(1, "ESP32-S3", sample_trial=2)
        self.assertIsNone(self.worker.poll_once())
        self.assertIsNone(self.worker.poll_once())
        self.assertEqual(self.mock.calls, [])
        self.assertEqual(self.row(1)["measurement_status"], "pending")
        events = [json.loads(l)["event"] for l in self.worker.journal.read_text().splitlines()]
        self.assertEqual(events.count("not_hil_study"), 1)

    def test_method_record_in_journal(self):
        """Each trial's journal entry records how it was measured."""
        self.script["default"] = {"inference_ms": 30.0}
        self.host.publish(1, "ESP32-S3", sample_trial=2)
        self.worker.poll_once()
        done = [json.loads(l) for l in self.worker.journal.read_text().splitlines() if '"measure_done"' in l][-1]
        method = done["details"]["method"]
        self.assertEqual(method["board"], "ESP32-S3")
        self.assertIn("esp-tflite-micro", method["runtime"])
        self.assertEqual(method["repetitions"], {"timed_runs": 10, "warmup_runs": 3})
        self.assertIn("median of 10", method["aggregation"])
        self.assertIn("not timed per trial", method["frontend_latency"]["method"])
        self.assertIn("boards.esp32s3.threads_1", method["frontend_latency"]["method"])
        self.assertTrue(method["frontend_latency"]["source"])
        self.assertEqual(method["power_source"], "measured")
        self.assertIn("board_power_measured.yaml", method["energy_method"])

    def test_peak_ram_is_blank_by_default_and_journaled(self):
        """peak_ram_bytes stays blank unless enabled; the measured value is always in the journal."""
        self.script["default"] = {"inference_ms": 30.0, "peak_ram_bytes": 123456}
        self.host.publish(1, "ESP32-S3", sample_trial=2)
        self.worker.poll_once()
        self.assertEqual(self.row(1)["peak_ram_bytes"], "")
        done = [json.loads(l) for l in self.worker.journal.read_text().splitlines() if '"measure_done"' in l][-1]
        self.assertEqual(done["details"]["peak_ram_bytes_measured"], 123456)
        self.host.finalize(1)
        self.worker.report_peak_ram = True
        self.host.publish(2, "ESP32-S3", sample_trial=2)
        self.worker.poll_once()
        self.assertEqual(self.row(2)["peak_ram_bytes"], "123456")

    def test_norm_header_from_the_trial_model(self):
        """The trial's crest_logmel_norm.h uses the model's input quantization, checked against the JSON."""
        self.script["default"] = {"inference_ms": 30.0}
        self.host.publish(1, "ESP32-S3", sample_trial=2)
        self.worker.poll_once()
        (header,) = list(self.worker.workdir.glob("trial_001_*/crest_logmel_norm.h"))
        text = header.read_text()
        self.assertIn("input scale 0.025071043521165848, zero point -22", text)
        self.assertIn("#define CREST_LOGMEL_NORM_NUM_MELS 64", text)

    def test_input_quantization_mismatch_is_an_error(self):
        """A request whose input quantization differs from its model is not measured as valid."""
        self.script["default"] = {"inference_ms": 30.0}
        row, request = self.host.publish(1, "ESP32-S3", sample_trial=2, write_files=False)
        request["input_quantization"] = {"scale": 0.5, "zero_point": 0}
        self.host.write_files(1, request, sample_trial=2)
        self.worker.poll_once()
        r = self.row(1)
        self.assertEqual((r["measurement_status"], r["measurement_failure_reason"]), ("error", "deployment_error"))
        done = [json.loads(l) for l in self.worker.journal.read_text().splitlines() if '"measure_done"' in l][-1]
        self.assertEqual(done["details"]["board"]["worker_reason"], "request_mismatch")
        self.assertEqual(self.mock.calls, [])

    def test_cli_mock_mode(self):
        """python -m crest.hil_worker RUN --mock SCRIPT, one measurement."""
        script = Path(self.tmp.name) / "mock.yaml"
        script.write_text(yaml.safe_dump({"default": {"inference_ms": 12.5}}))
        self.host.publish(1, "Pi4", sample_trial=3)
        hw.main([str(self.host.folder), "--protocol", str(NAS_REPO / "nas" / "protocol.py"), "--mock", str(script),
                 "--workdir", str(Path(self.tmp.name) / "cli_work"), "--max-measurements", "1", "--poll-s", "0.05"])
        r = self.row(1)
        self.assertEqual(r["measurement_status"], "valid")
        self.assertAlmostEqual(float(r["inference_latency_ms"]), 12.5)


@unittest.skipUnless(HAVE_NAS, "needs CREST_NAS_REPO (sample models)")
class BuildCacheStagingTests(unittest.TestCase):
    """MCU trials restage into one candidate dir and keep arduino-cli's build path."""

    def test_restage_keeps_build_dir_and_replaces_sources(self):
        stage = hb._load(hb.BENCH_DIR / "stage_tflite_candidate.py", "crest_stage_tflite_candidate")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            backend = hb.McuBackend("RP2040", build_cache=tmp / "cache")
            first = tmp / "t1"
            first.mkdir()
            cand = backend._stage(hb.Trial("RP2040", 1, "a", SAMPLE / "trial_001_dummy.tflite", {}, first), stage)
            self.assertEqual(cand, tmp / "cache" / "rp2040" / hb.CANDIDATE_NAME)
            (cand / ".arduino-build" / "x").mkdir(parents=True)
            (cand / ".arduino-build" / "x" / "lib.o").write_bytes(b"cached")
            (cand / "stale_from_previous_trial.txt").write_text("old")
            second = tmp / "t2"
            second.mkdir()
            other = ROOT / "models" / "rp2040_bench" / "DSCNN_64_DW_5_1s_int8" / "g_model.tflite"
            model = other if other.exists() else SAMPLE / "trial_002_dummy.tflite"
            again = backend._stage(hb.Trial("RP2040", 2, "b", model, {}, second), stage)
            self.assertEqual(again, cand)
            self.assertEqual((cand / ".arduino-build" / "x" / "lib.o").read_bytes(), b"cached")
            self.assertFalse((cand / "stale_from_previous_trial.txt").exists())
            self.assertEqual((cand / "g_model.tflite").read_bytes(), model.read_bytes())
            self.assertTrue((cand / f"{hb.CANDIDATE_NAME}.ino").exists())
            self.assertTrue((second / "rp2040_candidate.json").exists())

    def test_no_build_cache_uses_a_fresh_trial_dir(self):
        stage = hb._load(hb.BENCH_DIR / "stage_tflite_candidate.py", "crest_stage_tflite_candidate")
        with tempfile.TemporaryDirectory() as tmp:
            backend = hb.McuBackend("ESP32-S3", build_cache=None)
            cand = backend._stage(hb.Trial("ESP32-S3", 1, "a", SAMPLE / "trial_002_dummy.tflite", {}, Path(tmp)), stage)
            self.assertEqual(cand, Path(tmp) / "xiao_esp32s3_candidate")


class ReadingTests(unittest.TestCase):
    """invalid_measurement for untrustworthy readings."""

    def test_invalid_readings(self):
        self.assertEqual(hw.invalid_reading(0.03, [30000.0] * 10), "")
        self.assertEqual(hw.invalid_reading(0.03, []), "")  # the Pi bench reports no per-run samples
        for t, samples in ((float("nan"), []), (-0.001, []), (None, []), (0.03, [30000.0, float("inf")]),
                           (0.03, [10000.0] * 10)):
            self.assertNotEqual(hw.invalid_reading(t, samples), "", (t, samples))


@unittest.skipUnless(HAVE_NAS, "needs CREST_NAS_REPO (sample models)")
class McuClassificationTests(unittest.TestCase):
    """Bench outcomes -> HIL_write.md reasons; ESP32-S3 internal SRAM first, then PSRAM."""

    def run_with(self, platform, results):
        """``results``: a list consumed in order, or a function of the memory being tried."""
        class Scripted(hb.McuBackend):
            def _attempt(self, candidate, info, arena_kb, memory, runs, warmup, port, out_dir):
                self.seen.append((arena_kb, memory))
                return dict(results(memory) if callable(results) else results.pop(0))
        with tempfile.TemporaryDirectory() as tmp:
            backend = Scripted(platform, port="/dev/null", build_cache=Path(tmp) / "cache")
            backend.seen = []
            trial = hb.Trial(platform, 1, "a", SAMPLE / "trial_002_dummy.tflite", {}, Path(tmp))
            return backend.measure(trial, 10, 3), backend.seen

    def test_reason_mapping(self):
        cases = {"compile_failed": ("error", "compile_error"), "upload_failed": ("error", "deployment_error"),
                 "invoke_failed": ("error", "inference_error"), "timeout_no_telemetry": ("error", "device_timeout"),
                 "flash_overflow": ("infeasible", "flash_limit"), "ram_overflow": ("infeasible", "ram_limit"),
                 "serial_disconnected": ("error", "connection_error"), "no_results_file": ("error", "deployment_error"),
                 "watchdog_reset": ("error", "inference_error"), "panic_reset": ("error", "inference_error"),
                 "bench_timeout": ("error", "device_timeout")}
        for bench_reason, want in cases.items():
            result, _ = self.run_with("RP2040", [{"status": "infeasible", "reason": bench_reason}] * 40)
            self.assertEqual((result.status, result.reason), want, bench_reason)
            self.assertEqual(result.details["bench_reason"], bench_reason)
        result, _ = self.run_with("RP2040", [{"status": "infeasible", "reason": "invoke_failed"}])
        self.assertTrue(result.ram_pass)

    def test_frontend_overhead_counts_toward_ram_pass(self):
        """RP2040: the model fits alone but not with the streaming front end -> ram_limit."""
        near_cap = {"status": "ok", "median_invoke_us": 500000.0, "invoke_us": [500000] * 10,
                    "arena_used_bytes": 150_000, "ram_bytes": 50_512 + 170 * 1024, "flash_bytes": 400000}
        # deployed internal RAM = 50,512 + 150,000 = 200,512; + 27,348 overhead > 225,000
        result, _ = self.run_with("RP2040", lambda memory: near_cap)
        self.assertEqual((result.status, result.reason, result.ram_pass), ("infeasible", "ram_limit", False))
        self.assertFalse(result.details["deployed_ram"]["fits"])
        self.assertEqual(result.details["deployed_ram"]["frontend_overhead_bytes"], hb.FRONTEND_OVERHEAD_BYTES[("RP2040", 64)])
        self.assertAlmostEqual(result.details["inference_s_measured"], 0.5)
        small = dict(near_cap, arena_used_bytes=100_000)
        result, _ = self.run_with("RP2040", lambda memory: small)  # 150,512 + 27,348 fits
        self.assertEqual((result.status, result.ram_pass), ("ok", True))

    def test_esp32_moves_to_psram_when_only_the_frontend_does_not_fit(self):
        """ESP32-S3: internal arena runs but leaves no DRAM for the front end -> PSRAM arena."""
        internal_full = {"status": "ok", "median_invoke_us": 80000.0, "invoke_us": [80000] * 10,
                         "arena_used_bytes": 230 * 1024, "ram_bytes": 46_028 + 232 * 1024, "flash_bytes": 1000000}
        psram_ok = dict(internal_full, ram_bytes=46_028, median_invoke_us=95000.0, invoke_us=[95000] * 10)
        result, seen = self.run_with("ESP32-S3", lambda memory: internal_full if memory == "internal_sram" else psram_ok)
        self.assertEqual([m for _, m in seen], ["internal_sram", "psram"])
        self.assertEqual((result.status, result.ram_pass, result.details["memory_location"]), ("ok", True, "psram"))
        self.assertAlmostEqual(result.inference_s, 0.095)

    def test_esp32_psram_fallback_counts_the_arena_once(self):
        too_small = {"status": "infeasible", "reason": "arena_too_small"}
        ok = {"status": "ok", "median_invoke_us": 80000.0, "invoke_us": [80000] * 10, "arena_used_bytes": 300000,
              "ram_bytes": 60000, "flash_bytes": 1000000}
        result, seen = self.run_with("ESP32-S3", lambda memory: too_small if memory == "internal_sram" else ok)
        # PSRAM starts where the internal walk would have continued (no smaller arena retried).
        self.assertEqual(seen[-1], (hb.ESP32_INTERNAL_MAX_KB + 32, "psram"))
        self.assertEqual(seen[-2][0], hb.ESP32_INTERNAL_MAX_KB)  # internal walked up to its limit first
        self.assertTrue(all(m == "internal_sram" for _, m in seen[:-1]))
        self.assertEqual((result.status, result.ram_pass), ("ok", True))
        self.assertEqual(result.details["memory_location"], "psram")
        self.assertEqual(result.peak_ram_bytes, 60000 + 300000)  # static DRAM (no arena) + PSRAM arena used, once
        result, seen = self.run_with("ESP32-S3", lambda memory: too_small if memory == "internal_sram"
                                     else {"status": "infeasible", "reason": "psram_alloc_failed"})
        self.assertEqual((result.status, result.reason, result.ram_pass), ("infeasible", "ram_limit", False))


class ArenaSizingTests(unittest.TestCase):
    """The next arena comes from TFLM's "missing: N", not fixed steps."""

    def test_next_arena_from_missing(self):
        self.assertEqual(hb.next_arena_kb(264, 545_372, 32), 264 + 533 + hb.ARENA_MARGIN_KB)
        self.assertEqual(hb.next_arena_kb(64, None, 32), 96)

    def test_missing_is_read_from_the_results_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.txt"
            path.write_text("#   DUT READY\n#   Failed to resize buffer. Requested: 806912, available 261540, missing: 545372\n")
            self.assertEqual(hb.tflm_missing_bytes({"path": str(path)}), 545_372)
            path.write_text("no allocation message\n")
            self.assertIsNone(hb.tflm_missing_bytes({"path": str(path)}))


@unittest.skipUnless(HAVE_NAS, "needs CREST_NAS_REPO (sample models)")
class EspArenaJumpTests(unittest.TestCase):
    """trial-004-like case: internal SRAM can't hold it; one jump into PSRAM sized from 'missing'."""

    def test_jumps_into_psram(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log = tmp / "attempt.txt"
            log.write_text("Failed to resize buffer. Requested: 806912, available 261540, missing: 545372\n")
            ok = {"status": "ok", "median_invoke_us": 900000.0, "invoke_us": [900000] * 10, "arena_used_bytes": 830_000,
                  "ram_bytes": 46_160, "flash_bytes": 1_040_000}

            class Scripted(hb.McuBackend):
                def _attempt(self, candidate, info, arena_kb, memory, runs, warmup, port, out_dir):
                    self.seen.append((arena_kb, memory))
                    need_kb = 232 + 533
                    return ok if memory == "psram" and arena_kb >= need_kb else \
                        {"status": "infeasible", "reason": "arena_too_small", "path": str(log)}
            backend = Scripted("ESP32-S3", port="/dev/null", build_cache=tmp / "cache")
            backend.seen = []
            result = backend.measure(hb.Trial("ESP32-S3", 4, "a", SAMPLE / "trial_002_dummy.tflite", {}, tmp), 10, 3)
            self.assertEqual(result.status, "ok")
            self.assertEqual(result.details["memory_location"], "psram")
            self.assertLessEqual(len(backend.seen), 3, backend.seen)  # internal start, one jump, PSRAM


class SerialReadTests(unittest.TestCase):
    """hil_protocol.run_dut_only stops on a terminal line and survives a reboot that drops the port."""

    class FakeSerial:
        def __init__(self, script):
            self.script = list(script)
            self.written = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def readline(self):
            if not self.script:
                return b""
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            return (item + "\n").encode()

        def write(self, data):
            self.written.append(data)

        def flush(self):
            pass

        def reset_input_buffer(self):
            pass

        @property
        def in_waiting(self):
            return 0

        def close(self):
            pass

    def run_with(self, sessions, timeout=5.0):
        from unittest.mock import patch
        import serial as pyserial
        from crest import hil_protocol
        opened = iter([self.FakeSerial(s) for s in sessions])
        with patch("crest.hil_protocol.serial.Serial", side_effect=lambda *a, **k: next(opened)):
            return hil_protocol.run_dut_only(dut_port="/dev/fake", baud_rate=115200, dut_ready_timeout_s=1.0,
                                             dut_timer_timeout_s=timeout), pyserial

    def test_stops_on_infeasible_line_without_waiting_for_the_timeout(self):
        import time
        start = time.monotonic()
        log, _ = self.run_with([["DUT READY", "Failed to resize buffer. missing: 1000",
                                 "board=x model=m run=0 invoke_us=-1 status=infeasible reason=arena_too_small"]], timeout=30)
        self.assertLess(time.monotonic() - start, 5)
        self.assertTrue(any("reason=arena_too_small" in l for l in log))

    def test_reconnects_after_a_reset_and_reads_the_reboot_reason(self):
        import serial as pyserial
        log, _ = self.run_with([
            ["DUT READY", pyserial.SerialException("device reports readiness to read but returned no data")],
            ["DUT READY", "board=x model=m run=0 invoke_us=-1 status=infeasible reason=watchdog_reset"],
        ], timeout=10)
        self.assertTrue(any(l.startswith("HIL_SERIAL_DISCONNECT") for l in log))
        self.assertIn("HIL_SERIAL_RECONNECTED", log)
        self.assertTrue(any("reason=watchdog_reset" in l for l in log))


class ReconnectResumeTests(unittest.TestCase):
    """After a reconnect, a plain reboot (DUT READY, no reset reason) gets START once more."""

    GATE = object()  # lines after this appear only once START has been (re)sent on this connection

    class GatedSerial(SerialReadTests.FakeSerial):
        def readline(self):
            if self.script and self.script[0] is ReconnectResumeTests.GATE:
                if not any(b"START" in w for w in self.written):
                    return b""
                self.script.pop(0)
            return super().readline()

    def setUp(self):
        from unittest.mock import patch
        from crest import hil_protocol
        patcher = patch.object(hil_protocol, "DUT_REBOOT_GRACE_S", 0.2)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_gated(self, sessions, timeout=10.0):
        from unittest.mock import patch
        from crest import hil_protocol
        self.fakes = [self.GatedSerial(s) for s in sessions]
        opened = iter(self.fakes)
        with patch("crest.hil_protocol.serial.Serial", side_effect=lambda *a, **k: next(opened)):
            return hil_protocol.run_dut_only(dut_port="/dev/fake", baud_rate=115200, dut_ready_timeout_s=1.0,
                                             dut_timer_timeout_s=timeout)

    RUN = "board=x model=m run={} invoke_us=30000 preprocess_us=-1 arena_used_bytes=1 status=ok"

    def test_plain_reboot_resends_start_and_finishes(self):
        import serial as pyserial
        log = self.run_gated([
            ["DUT READY", self.GATE, self.RUN.format(1), pyserial.SerialException("device disconnected")],
            ["DUT READY", self.GATE, self.RUN.format(1), self.RUN.format(2), "timer output: 0.030000"],
        ])
        for marker in ("HIL_SERIAL_RECONNECTED", "HIL_DUT_REBOOTED", "HIL_START_RESENT"):
            self.assertIn(marker, log)
        self.assertEqual(log[-1], "timer output: 0.030000")
        self.assertEqual(sum(b"START" in w for w in self.fakes[1].written), 1)  # resent once
        self.assertFalse(any(l.startswith("HIL_RESUME_FAILED") for l in log))
        self.assertEqual(hb.serial_recovery("\n".join(log))["outcome"], "resumed")
        # Only the second run's lines count (the bench slices after the marker).
        bench = hb._load(hb.BENCH_SCRIPT, "crest_run_rp2040_latency_bench")
        kept = bench.lines_after_resend(log)
        self.assertEqual([l for l in kept if "run=" in l], [self.RUN.format(1), self.RUN.format(2)])
        self.assertEqual(bench.lines_after_resend(["a", "b"]), ["a", "b"])

    def test_second_reboot_ends_at_once(self):
        import serial as pyserial
        import time
        started = time.monotonic()
        log = self.run_gated([
            ["DUT READY", pyserial.SerialException("device disconnected")],
            ["DUT READY", self.GATE, "DUT READY"],
        ], timeout=60)
        self.assertLess(time.monotonic() - started, 5)  # not the 60 s timer deadline
        self.assertIn("HIL_RESUME_FAILED reason=rebooted_again", log)
        self.assertEqual(hb.serial_recovery("\n".join(log)), {"disconnects": 1, "rebooted": True, "start_resent": True,
                                                              "outcome": "resume_failed", "reason": "rebooted_again"})

    def test_second_disconnect_ends_at_once_without_another_reconnect(self):
        import serial as pyserial
        import time
        started = time.monotonic()
        log = self.run_gated([
            ["DUT READY", pyserial.SerialException("device disconnected")],
            ["DUT READY", self.GATE, pyserial.SerialException("device disconnected")],
        ], timeout=60)  # a third open would raise StopIteration
        self.assertLess(time.monotonic() - started, 5)
        self.assertIn("HIL_RESUME_FAILED reason=disconnected_again", log)
        self.assertEqual(sum(1 for l in log if l.startswith("HIL_SERIAL_DISCONNECT")), 2)

    def test_watchdog_reboot_is_not_restarted(self):
        """READY followed by the reset reason stays a terminal failure (inference_error), no resend."""
        import serial as pyserial
        log = self.run_gated([
            ["DUT READY", pyserial.SerialException("device disconnected")],
            ["DUT READY", "board=x model=m run=0 invoke_us=-1 status=infeasible reason=watchdog_reset"],
        ])
        self.assertNotIn("HIL_START_RESENT", log)
        self.assertEqual(sum(b"START" in w for w in self.fakes[1].written), 0)
        self.assertTrue(any("reason=watchdog_reset" in l for l in log))

    def test_reconnect_without_reboot_keeps_reading(self):
        import serial as pyserial
        log = self.run_gated([
            ["DUT READY", pyserial.SerialException("device disconnected")],
            [self.RUN.format(1), "timer output: 0.030000"],
        ])
        self.assertNotIn("HIL_START_RESENT", log)
        self.assertEqual(hb.serial_recovery("\n".join(log))["outcome"], "reconnected")

    def test_no_disconnect_no_recovery_record(self):
        self.assertIsNone(hb.serial_recovery("DUT READY\ntimer output: 0.03"))
        self.assertEqual(hb.serial_recovery("HIL_SERIAL_DISCONNECT: x\nHIL_SERIAL_RECONNECT_FAILED")["outcome"],
                         "reconnect_failed")


class FakePiBench:
    """Stands in for run_rpi4_latency_bench: scripted session checks and bench results."""

    def __init__(self, sessions, benches):
        self.sessions, self.benches = list(sessions), list(benches)
        self.session_calls = self.bench_calls = 0

    def check_governors(self, device, required):
        self.session_calls += 1
        return self.sessions.pop(0)

    def bench_one(self, device, candidate, args):
        self.bench_calls += 1
        return self.benches.pop(0)


class RetryingPi(hb.Pi4Backend):
    def __init__(self, bench, **kwargs):
        self.waits = []
        super().__init__("pi.invalid", sleep=self.waits.append, **kwargs)
        self.fake = bench

    def _bench(self):
        return self.fake

    def _device(self, warmup):
        return object()


SSH_DOWN = {"ok": False, "error": "ssh: connect to host pi.invalid port 22: Connection timed out"}
SESSION_OK = {"ok": True, "governors": ["performance"] * 4}
BENCH_OK = {"status": "ok", "median_us": 930.0, "ram_bytes": 10_964_992, "flash_bytes": 10552, "file": "x.txt",
            "flags": "none"}


class PiRetryTests(unittest.TestCase):
    """Transient Pi link failures are retried with backoff and logged; others are not."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        model = Path(self.tmp.name) / "m.tflite"
        model.write_bytes(b"model")
        self.trial = hb.Trial("Pi4", 3, "attempt-1", model, {}, Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_recovers_after_transient_ssh_and_upload_failures(self):
        bench = FakePiBench([SSH_DOWN, SSH_DOWN, SESSION_OK, SESSION_OK],
                            [{"status": "infeasible", "reason": "upload_failed"}, BENCH_OK])
        pi = RetryingPi(bench)
        with self.assertLogs("crest.hil_backends", level="WARNING") as logs:
            result = pi.measure(self.trial, 10, 3)
        self.assertEqual(result.status, "ok")
        self.assertAlmostEqual(result.inference_s, 930e-6)
        self.assertEqual(pi.waits, [2.0, 5.0, 10.0])
        self.assertEqual([r["stage"] for r in result.details["retries"]], ["ssh", "ssh", "upload_failed"])
        self.assertEqual(result.details["attempts"], 4)
        self.assertEqual(len(logs.output), 3)

    def test_gives_up_with_connection_error(self):
        bench = FakePiBench([SSH_DOWN] * 4, [])
        pi = RetryingPi(bench)
        with self.assertLogs("crest.hil_backends", level="WARNING"):
            result = pi.measure(self.trial, 10, 3)
        self.assertEqual((result.status, result.reason), ("error", "connection_error"))
        self.assertEqual(bench.session_calls, 4)
        self.assertEqual(len(result.details["retries"]), 3)
        self.assertEqual(pi.waits, [2.0, 5.0, 10.0])

    def test_wrong_governor_is_not_retried(self):
        bench = FakePiBench([{"ok": False, "governors": ["ondemand"] * 4}], [])
        result = RetryingPi(bench).measure(self.trial, 10, 3)
        self.assertEqual((result.status, result.reason), ("error", "deployment_error"))
        self.assertEqual(result.details["worker_reason"], "governor")
        self.assertEqual(bench.session_calls, 1)

    def test_invoke_failure_is_not_retried(self):
        bench = FakePiBench([SESSION_OK], [{"status": "infeasible", "reason": "invoke_failed"}])
        result = RetryingPi(bench).measure(self.trial, 10, 3)
        self.assertEqual((result.status, result.reason), ("error", "inference_error"))
        self.assertEqual(bench.bench_calls, 1)

    def test_single_attempt_means_no_retry(self):
        bench = FakePiBench([SSH_DOWN], [])
        pi = RetryingPi(bench, attempts=1)
        result = pi.measure(self.trial, 10, 3)
        self.assertEqual(result.reason, "connection_error")
        self.assertEqual(pi.waits, [])


class OperatorSetTests(unittest.TestCase):
    """The worker's op sets must match what the sketch registers."""

    def test_esp32_ops_match_sketch_resolver(self):
        text = (ROOT / "sketches" / "crest_inference_latency.ino").read_text()
        block = text.split("#if defined(ARDUINO_ARCH_ESP32)\n  // Every op used", 1)[1].split("#else", 1)[0]
        names = re.findall(r"resolver\.Add(\w+)\(\)", block)
        count = int(re.search(r"MicroMutableOpResolver<(\d+)>", block).group(1))
        to_op = {"Add": "ADD", "Conv2D": "CONV_2D", "DepthwiseConv2D": "DEPTHWISE_CONV_2D",
                 "FullyConnected": "FULLY_CONNECTED", "MaxPool2D": "MAX_POOL_2D", "Mean": "MEAN", "Pack": "PACK",
                 "Quantize": "QUANTIZE", "ReduceMax": "REDUCE_MAX", "Relu": "RELU", "Reshape": "RESHAPE",
                 "Shape": "SHAPE", "Softmax": "SOFTMAX", "StridedSlice": "STRIDED_SLICE"}
        self.assertEqual(len(names), count)
        self.assertEqual({to_op[n] for n in names}, set(hb.ESP32_OPS))

    def test_rp2040_ops_are_in_all_ops_resolver(self):
        src = (ROOT / "tools" / "arduino-user" / "libraries" / "Arduino_TensorFlowLite" / "src" / "tensorflow" /
               "lite" / "micro" / "all_ops_resolver.cpp")
        if not src.exists():
            self.skipTest("Chirale submodule not present")
        text = src.read_text()
        to_call = {"ADD": "AddAdd", "CONV_2D": "AddConv2D", "DEPTHWISE_CONV_2D": "AddDepthwiseConv2D",
                   "FULLY_CONNECTED": "AddFullyConnected", "MAX_POOL_2D": "AddMaxPool2D", "MEAN": "AddMean",
                   "PACK": "AddPack", "QUANTIZE": "AddQuantize", "REDUCE_MAX": "AddReduceMax", "RELU": "AddRelu",
                   "RESHAPE": "AddReshape", "SHAPE": "AddShape", "SOFTMAX": "AddSoftmax",
                   "STRIDED_SLICE": "AddStridedSlice"}
        for op in hb.RP2040_OPS:
            self.assertIn(to_call[op] + "()", text, op)

    @unittest.skipUnless(HAVE_NAS, "needs CREST_NAS_REPO")
    def test_sample_models_are_supported(self):
        for n in (1, 2, 3):
            ops = hb.model_ops(SAMPLE / f"trial_00{n}_dummy.tflite")
            self.assertTrue(ops <= hb.ESP32_OPS and ops <= hb.RP2040_OPS, ops)


def _alive(pid):
    """True if ``pid`` exists and is not a zombie."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state != "Z"


def _wait_for(predicate, timeout_s=10.0):
    import time
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


@unittest.skipUnless(Path("/proc").is_dir(), "needs /proc")
class BenchProcessTests(unittest.TestCase):
    """Bench timeout (process group killed) and leftover-bench / busy-port detection."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.procs = []

    def tearDown(self):
        for proc in self.procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        self.tmp.cleanup()

    def spawn(self, *args):
        import subprocess
        import sys
        proc = subprocess.Popen([sys.executable, *args])
        self.procs.append(proc)
        return proc

    def test_exit_code_is_returned(self):
        import sys
        self.assertEqual(hb.run_in_group([sys.executable, "-c", "raise SystemExit(3)"], 30), 3)

    def test_timeout_kills_the_whole_group(self):
        """The bench and its children (arduino-cli, esptool) all die on timeout."""
        import sys
        import time
        pid_file = self.dir / "child.pid"
        script = ("import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', 'import time; "
                  f"time.sleep(60)']); open({str(pid_file)!r}, 'w').write(str(c.pid)); time.sleep(60)")
        started = time.monotonic()
        self.assertIsNone(hb.run_in_group([sys.executable, "-c", script], 2.0))
        self.assertLess(time.monotonic() - started, 20)
        child = int(pid_file.read_text())
        self.assertTrue(_wait_for(lambda: not _alive(child)), "grandchild survived the timeout")

    def test_interrupt_kills_the_group_and_propagates(self):
        """Ctrl+C no longer reaches the bench's own group, so the worker must kill it."""
        import subprocess
        import sys
        from unittest import mock
        started = []
        real = subprocess.Popen

        class Interrupted(real):
            def wait(self, timeout=None):
                if not started:
                    started.append(self.pid)
                    raise KeyboardInterrupt
                return super().wait(timeout)

        with mock.patch.object(hb.subprocess, "Popen", Interrupted):
            with self.assertRaises(KeyboardInterrupt):
                hb.run_in_group([sys.executable, "-c", "import time; time.sleep(60)"], 30)
        self.assertTrue(_wait_for(lambda: not _alive(started[0])))

    def test_bench_runs_in_its_own_session(self):
        import os
        import sys
        out = self.dir / "sid"
        code = hb.run_in_group([sys.executable, "-c", f"import os; open({str(out)!r}, 'w').write(str(os.getsid(0)))"], 30)
        self.assertEqual(code, 0)
        self.assertNotEqual(int(out.read_text()), os.getsid(0))

    def test_attempt_timeout_is_reported(self):
        """McuBackend._attempt: a killed bench -> bench_timeout with the board's limit."""
        from unittest import mock
        backend = hb.McuBackend("ESP32-S3", port="/dev/null", build_cache=None, bench_timeout_s=7)
        self.assertEqual(hb.McuBackend("RP2040", build_cache=None).bench_timeout_s, hb.BENCH_TIMEOUT_S["RP2040"])
        seen = {}
        def fake(cmd, timeout_s, **kwargs):
            seen["timeout_s"] = timeout_s
            return None
        with mock.patch.object(hb, "run_in_group", fake):
            result = backend._attempt(self.dir, {"window": 98, "channels": 64, "total_macs": 1_000_000}, 64,
                                      "internal_sram", 10, 3, "/dev/null", self.dir)
        self.assertEqual(seen["timeout_s"], 7)
        self.assertEqual((result["status"], result["reason"], result["timeout_s"]), ("error", "bench_timeout", 7))

    def test_port_holders_and_leftover_benches(self):
        port = self.dir / "ttyACM9"
        port.write_text("")
        ready = self.dir / "ready"
        holder = self.spawn("-c", f"import time; f = open({str(port)!r}); open({str(ready)!r}, 'w'); time.sleep(60)")
        self.assertTrue(_wait_for(ready.exists))
        with port.open():  # the worker's own handle is not "busy"
            pids = [h["pid"] for h in hb.port_holders(str(port))]
        self.assertEqual(pids, [holder.pid])
        bench = self.spawn("-c", "import time; time.sleep(60)", str(hb.BENCH_SCRIPT), "--board", "xiao_esp32s3",
                           "--port", "/dev/ttyACM7")
        self.assertTrue(_wait_for(lambda: hb.leftover_benches("xiao_esp32s3")))
        self.assertEqual([b["pid"] for b in hb.leftover_benches("xiao_esp32s3")], [bench.pid])
        self.assertEqual([b["pid"] for b in hb.leftover_benches("rp2040", "/dev/ttyACM7")], [bench.pid])  # same port
        self.assertEqual(hb.leftover_benches("rp2040", "/dev/ttyACM0"), [])

    def test_mcu_backend_busy_until_the_port_is_free(self):
        port = self.dir / "ttyACM8"
        port.write_text("")
        ready = self.dir / "ready"
        backend = hb.McuBackend("ESP32-S3", port=str(port), build_cache=None)
        self.assertIsNone(backend.busy())
        holder = self.spawn("-c", f"import time; f = open({str(port)!r}); open({str(ready)!r}, 'w'); time.sleep(60)")
        self.assertTrue(_wait_for(ready.exists))
        info = backend.busy()
        self.assertEqual([h["pid"] for h in info["port_holders"]], [holder.pid])
        holder.kill()
        holder.wait()
        self.assertIsNone(backend.busy())


class BusyMock(hb.MockBackend):
    """A mock board that can be marked as held by another process."""

    busy_info = None

    def busy(self):
        return self.busy_info


@unittest.skipUnless(HAVE_NAS, "needs CREST_NAS_REPO (crest_integration checkout with deployment/sample_64)")
class WorkerRobustnessTests(unittest.TestCase):
    """Busy boards are skipped without writing a result; stray temp files; power source."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = nas_protocol.load_protocol(NAS_REPO / "nas" / "protocol.py")
        self.host = Host(Path(self.tmp.name) / "run", self.p)
        self.script = {"default": {"inference_ms": 30.0}}
        self.mock = BusyMock(self.script)

    def tearDown(self):
        self.tmp.cleanup()

    def worker(self, **kwargs):
        return hw.Worker(self.host.folder, self.p, {p: self.mock for p in hw.PLATFORMS}, Path(self.tmp.name) / "work",
                         board_present=lambda platform: True, recover_wait_s=0.1, recover_poll_s=0.05, **kwargs)

    def events(self, worker):
        return [json.loads(l)["event"] for l in worker.journal.read_text().splitlines()]

    def test_busy_board_is_not_dispatched_and_the_row_stays_pending(self):
        worker = self.worker()
        self.mock.busy_info = {"platform": "ESP32-S3", "port": "/dev/ttyACM0",
                               "leftover_benches": [{"pid": 4242, "cmdline": "run_rp2040_latency_bench.py"}],
                               "port_holders": [{"pid": 4242, "cmdline": "run_rp2040_latency_bench.py"}]}
        self.host.publish(1, "ESP32-S3", sample_trial=2)
        with self.assertLogs("crest.hil_worker", level="WARNING") as logs:
            self.assertIsNone(worker.poll_once())
        self.assertTrue(any("busy" in line and "4242" in line for line in logs.output))
        self.assertIsNone(worker.poll_once())
        self.assertEqual(self.mock.calls, [])
        r = self.host.rows()[0]
        self.assertEqual((r["measurement_status"], r["measurement_failure_reason"]), ("pending", ""))
        self.assertEqual(self.events(worker).count("board_busy"), 1)  # warned once per change
        self.mock.busy_info = None  # the leftover bench exited
        self.assertEqual(worker.poll_once().outcome, WRITTEN)
        self.assertEqual(self.host.rows()[0]["measurement_status"], "valid")
        self.assertIn("board_free", self.events(worker))

    def test_startup_warns_about_busy_boards_and_stray_tmp_files(self):
        stray = self.host.folder / "tmpab12cd"
        stray.write_bytes(b"partial")
        self.mock.busy_info = {"platform": "x", "port": "/dev/ttyACM0", "leftover_benches": [], "port_holders": []}
        worker = self.worker()
        with self.assertLogs("crest.hil_worker", level="WARNING") as logs:
            found = worker.startup_checks()
        self.assertEqual(found["stray_tmp_files"], ["tmpab12cd"])
        self.assertEqual(sorted(found["busy"]), sorted(hw.PLATFORMS))
        self.assertTrue(stray.exists())  # warned, not deleted
        self.assertTrue(any("stray temp file" in line for line in logs.output))
        self.assertIn("stray_tmp_files", self.events(worker))

    def test_clean_startup_is_silent(self):
        worker = self.worker()
        self.assertEqual(worker.startup_checks(), {})

    def energy_row(self, platform, **kwargs):
        worker = self.worker(**kwargs)
        self.host.publish(1, platform, sample_trial=2)
        worker.poll_once()
        return self.host.rows()[0], worker

    def test_esp32_energy_uses_measured_power_by_default(self):
        from crest import worker_energy as we
        r, worker = self.energy_row("ESP32-S3")
        want = we.energy_per_window_mj("ESP32-S3", 0.030, 1.0, 1.0, mel_bins=64, power_source="measured")
        self.assertEqual(r["energy_source"], "measured")
        self.assertAlmostEqual(float(r["energy_mj"]), want.energy_mj, places=9)
        self.assertEqual(worker.power_sources["ESP32-S3"], "measured")

    def test_datasheet_power_can_be_selected(self):
        from crest import worker_energy as we
        r, _ = self.energy_row("ESP32-S3", power_sources={p: "datasheet" for p in hw.PLATFORMS})
        want = we.energy_per_window_mj("ESP32-S3", 0.030, 1.0, 1.0, mel_bins=64)
        self.assertEqual(r["energy_source"], "estimated")
        self.assertAlmostEqual(float(r["energy_mj"]), want.energy_mj, places=9)

    def test_other_boards_stay_on_the_datasheet(self):
        r, _ = self.energy_row("RP2040")
        self.assertEqual(r["energy_source"], "estimated")

    def test_cli_power_and_timeout_options(self):
        args = hw.parse_args(["run"])
        self.assertFalse(args.datasheet_power)
        self.assertEqual((args.rp2040_bench_timeout_s, args.esp32_bench_timeout_s),
                         (hb.BENCH_TIMEOUT_S["RP2040"], hb.BENCH_TIMEOUT_S["ESP32-S3"]))
        self.assertLess(max(hb.BENCH_TIMEOUT_S.values()), 120)
        args = hw.parse_args(["run", "--datasheet-power", "--esp32-bench-timeout-s", "45"])
        backends = hw.build_backends(args)
        self.assertEqual(backends["ESP32-S3"].bench_timeout_s, 45)
        self.assertTrue(args.datasheet_power)


class RecoveryMock(hb.MockBackend):
    """Returns a scripted BoardResult (with the bench's serial_recovery record)."""

    result = None

    def measure(self, trial, runs, warmup):
        self.calls.append(trial)
        return self.result


@unittest.skipUnless(HAVE_NAS, "needs CREST_NAS_REPO (crest_integration checkout with deployment/sample_64)")
class SerialRecoveryJournalTests(unittest.TestCase):
    """The worker journals what the bench did after a mid-measurement drop."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = nas_protocol.load_protocol(NAS_REPO / "nas" / "protocol.py")
        self.host = Host(Path(self.tmp.name) / "run", self.p)
        self.mock = RecoveryMock({})
        self.worker = hw.Worker(self.host.folder, self.p, {p: self.mock for p in hw.PLATFORMS},
                                Path(self.tmp.name) / "work", board_present=lambda platform: True,
                                recover_wait_s=0.1, recover_poll_s=0.05)

    def tearDown(self):
        self.tmp.cleanup()

    def events(self):
        return [json.loads(l) for l in self.worker.journal.read_text().splitlines()]

    def test_resumed_measurement_is_valid_and_journaled(self):
        recovery = {"disconnects": 1, "rebooted": True, "start_resent": True, "outcome": "resumed"}
        self.mock.result = hb.BoardResult("ok", ram_pass=True, inference_s=0.03, samples_us=[30000.0] * 10,
                                          details={"serial_recovery": recovery})
        self.host.publish(1, "ESP32-S3", sample_trial=2)
        self.assertEqual(self.worker.poll_once().outcome, WRITTEN)
        self.assertEqual(self.host.rows()[0]["measurement_status"], "valid")
        event = next(e for e in self.events() if e["event"] == "dut_resumed_after_reboot")
        self.assertEqual((event["trial"], event["status"], event["recovery"]), ("1", "ok", recovery))

    def test_failed_resume_is_connection_error_and_journaled(self):
        recovery = {"disconnects": 2, "rebooted": True, "start_resent": True, "outcome": "resume_failed",
                    "reason": "disconnected_again"}
        self.mock.result = hb.BoardResult("error", "connection_error", details={"serial_recovery": recovery})
        self.host.publish(1, "ESP32-S3", sample_trial=2)
        self.worker.poll_once()
        r = self.host.rows()[0]
        self.assertEqual((r["measurement_status"], r["measurement_failure_reason"]), ("error", "connection_error"))
        names = [e["event"] for e in self.events()]
        self.assertIn("dut_resume_failed", names)
        self.assertLess(names.index("dut_resume_failed"), names.index("measure_done"))


ESP32_DRAM_OVERFLOW_LOG = (
    # Real linker output from analysis_scripts/hil_worker/results/esp32-t4a-1 (2026-11-30, 700 timed runs +
    # 232 KiB internal arena); only the toolchain path prefix is shortened.
    "<esp-x32>/bin/../lib/gcc/xtensa-esp-elf/14.2.0/../../../../xtensa-esp-elf/bin/ld: DRAM segment data does not fit.\n"
    "<esp-x32>/bin/../lib/gcc/xtensa-esp-elf/14.2.0/../../../../xtensa-esp-elf/bin/ld: DRAM segment data does not fit.\n"
    "<esp-x32>/bin/../lib/gcc/xtensa-esp-elf/14.2.0/../../../../xtensa-esp-elf/bin/ld: "
    "region `dram0_0_seg' overflowed by 1592 bytes\n"
    "collect2: error: ld returned 1 exit status\n"
    "Error during build: exit status 1\n"
)


class LinkerOverflowTests(unittest.TestCase):
    """ESP32 (and any) "region ... overflowed by N bytes" -> RAM or flash overflow with N."""

    def test_real_esp32_dram_overflow(self):
        from crest.microcontrollers import arduino_base as ab
        self.assertEqual(ab._classify_compile_failure(ESP32_DRAM_OVERFLOW_LOG), "ram")
        self.assertEqual(ab.overflow_amount(ESP32_DRAM_OVERFLOW_LOG, "ram"), (1592, "dram0_0_seg"))
        self.assertEqual(ab.overflow_amount(ESP32_DRAM_OVERFLOW_LOG, "flash"), (None, None))

    def test_region_kinds(self):
        from crest.microcontrollers import arduino_base as ab
        cases = {"iram0_0_seg": "ram", "dram0_0_seg": "ram", "RAM": "ram", "rtc_slow_seg": "ram",
                 "iram0_2_seg": "flash", "drom0_0_seg": "flash", "irom0_0_seg": "flash", "FLASH": "flash"}
        for region, kind in cases.items():
            log = f"ld: region `{region}' overflowed by 12 bytes\n"
            self.assertEqual(ab._classify_compile_failure(log), kind, region)
            self.assertEqual(ab.overflow_amount(log, kind), (12, region), region)
        both = "ld: region `iram0_0_seg' overflowed by 8 bytes\nld: region `dram0_0_seg' overflowed by 4 bytes\n"
        self.assertEqual(ab.overflow_amount(both, "ram"), (12, "iram0_0_seg,dram0_0_seg"))
        self.assertIsNone(ab._classify_compile_failure("Sketch uses 1000 bytes (1%) of program storage space."))

    def test_bench_summary_round_trip(self):
        bench = hb._load(hb.BENCH_SCRIPT, "crest_run_rp2040_latency_bench")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.txt"
            path.write_text("# summary:\n#   status=infeasible reason=ram_overflow overflow_bytes=1592 "
                            "overflow_region=dram0_0_seg\n#\n# raw lines:\n")
            parsed = bench.parse_results_file(path)
        self.assertEqual((parsed["reason"], parsed["overflow_bytes"], parsed["overflow_region"]),
                         ("ram_overflow", 1592, "dram0_0_seg"))


@unittest.skipUnless(HAVE_NAS, "needs CREST_NAS_REPO (sample models)")
class LinkerOverflowHandlingTests(unittest.TestCase):
    """A linker RAM overflow goes through the same handling as the RP2040's, with N in the journal details."""

    run_with = McuClassificationTests.run_with

    OVERFLOW = {"status": "infeasible", "reason": "ram_overflow", "overflow_bytes": 1592,
                "overflow_region": "dram0_0_seg"}

    def test_rp2040_linker_overflow_is_ram_limit_with_bytes(self):
        result, _ = self.run_with("RP2040", [dict(self.OVERFLOW, overflow_region="RAM")])
        self.assertEqual((result.status, result.reason, result.ram_pass), ("infeasible", "ram_limit", False))
        self.assertEqual(result.details["linker_overflow"], {"bytes": 1592, "region": "RAM"})

    def test_esp32_internal_overflow_falls_back_to_psram_then_ram_limit(self):
        result, seen = self.run_with("ESP32-S3", lambda memory: dict(self.OVERFLOW))
        self.assertEqual([m for _, m in seen], ["internal_sram", "psram"])  # same policy as arena_too_small
        self.assertEqual((result.status, result.reason, result.ram_pass), ("infeasible", "ram_limit", False))
        self.assertEqual(result.details["linker_overflow"], {"bytes": 1592, "region": "dram0_0_seg"})
        self.assertEqual(result.details["attempts"][0]["overflow_bytes"], 1592)


if __name__ == "__main__":
    unittest.main()
