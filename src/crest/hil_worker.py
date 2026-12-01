# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""NAS hardware worker: measure the host's dummy models and fill report.csv.

Implements the worker loop of the course repo's ``Hardware_Integration_Guide.md``
(``crest_integration``), using the host's own ``nas/protocol.py`` (loaded by
:mod:`crest.nas_protocol`) for the CSV schema and commit rules:

1. Poll the run folder: read ``config.txt`` (run ID) and ``report.csv``.
2. Take the last row if ``trial_status=active`` and ``measurement_status=pending``.
3. Wait until ``trial_NNN_config.json`` and ``trial_NNN_dummy.tflite`` exist and
   agree with the row: ``run_id``, ``trial_num``, ``attempt_id``, platform,
   dummy SHA-256 (JSON ``dummy_sha256`` == CSV ``model_hash`` == file hash),
   the feature manifest's ``cache_fingerprint`` and mel count, and the model's
   input quantization. Until then, retry; never benchmark an incomplete or
   stale request. Each ``(run_id, trial_num, attempt_id)`` is measured once.
4. Generate ``crest_logmel_norm.h`` for the trial from the manifest and the
   ``.tflite`` (:mod:`export_logmel_norm_tables`), dispatch to the board named
   in the request (RP2040, ESP32-S3 or Pi4 at 1 thread) and measure the median
   inference time over ``--runs`` timed runs after ``--warmup``.
5. Fill latency and energy with
   :func:`crest.worker_measurement.latency_and_energy_fields` (whole-window
   log-mel + inference <= 1000 * S, streaming energy; power per
   ``DEFAULT_POWER_SOURCES``: ESP32-S3 measured, others datasheet), and write
   the hardware columns once through :mod:`crest.worker_results`. A row that
   timed out or was replaced meanwhile is discarded, never overwritten.

``--mock SCRIPT`` (JSON or YAML, see :class:`crest.hil_backends.MockBackend`)
replaces every board, for testing in a local folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import shutil
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Mapping, Optional, Set, Tuple

import yaml

from crest import hil_backends as hb
from crest import nas_protocol
from crest import worker_measurement as wm
from crest.worker_results import CommitOutcome, CsvReportSink, ResultSink

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORK_ROOT = REPO_ROOT / "analysis_scripts" / "hil_worker" / "results"
DEFAULT_PREPROCESSING = REPO_ROOT / "analysis_scripts" / "energy" / "preprocessing.yaml"
PLATFORMS = ("RP2040", "ESP32-S3", "Pi4")
# Timed and warm-up runs per measurement. crest.hil_warm_cache compiles with the
# same values, because they are compile flags and select the build path.
# Guard 2: after these MCU failures, wait this long for the board's USB ID to reappear.
RECOVERY_CHECK_REASONS = ("device_timeout", "inference_error", "connection_error", "deployment_error")
RECOVER_WAIT_S = 30.0
DEFAULT_RUNS = 10
DEFAULT_WARMUP = 3
# Power behind energy_mj, per board: the ESP32-S3 has INA228 measurements
# (analysis_scripts/energy/board_power_measured.yaml); the others use the datasheet
# ranges (board_power.yaml) until measured. --datasheet-power selects the datasheet for all.
DEFAULT_POWER_SOURCES = {"RP2040": "datasheet", "ESP32-S3": "measured", "Pi4": "datasheet"}
LOG = logging.getLogger("crest.hil_worker")


class NotReady(Exception):
    """The request's files are missing or do not match the row yet; retry later."""


@dataclass
class Request:
    """A pending row with its verified files."""

    row: Dict[str, str]
    request: Dict[str, Any]
    model_path: Path
    manifest_path: Path

    @property
    def identity(self) -> Tuple[str, str, str]:
        """``(run_id, trial_num, attempt_id)``."""
        return self.row["run_id"], self.row["trial_num"], self.row["attempt_id"]


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _norm_tables() -> ModuleType:
    return hb._load(REPO_ROOT / "analysis_scripts" / "rp2040_logmel" / "export_logmel_norm_tables.py",
                    "crest_export_logmel_norm_tables")


def pending_row(rows) -> Optional[Dict[str, str]]:
    """The active, pending row (only the last row can be active), if any."""
    if rows and rows[-1]["trial_status"] == "active" and rows[-1]["measurement_status"] == "pending":
        return rows[-1]
    return None


def verify_request(folder: Path, row: Mapping[str, str]) -> Request:
    """Load and check the request files for a pending row; raise :class:`NotReady` otherwise."""
    base = f"trial_{int(row['trial_num']):03}"
    json_path, model_path = folder / f"{base}_config.json", folder / f"{base}_dummy.tflite"
    if not json_path.exists() or not model_path.exists():
        raise NotReady(f"{base}: request JSON or dummy model not present yet")
    try:
        request = json.loads(json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise NotReady(f"{base}: request JSON not complete ({exc})") from exc
    # HIL_write.md step 3: run ID, trial number, attempt ID, platform, mel bins and
    # architecture ID between row and request; the model's SHA-256 against both
    # the CSV model_hash and the JSON dummy_sha256.
    checks = {
        "run_id": (str(request.get("run_id")), row["run_id"]),
        "trial_num": (str(request.get("trial_num")), row["trial_num"]),
        "attempt_id": (str(request.get("attempt_id")), row["attempt_id"]),
        "platform": (str(request.get("platform")), row["platform"]),
        "mel_bins": (str(request.get("mel_bins")), row["mel_bins"]),
        "architecture_id": (str(request.get("architecture_id")), row["architecture_id"]),
    }
    for name, (got, want) in checks.items():
        if got != want:
            raise NotReady(f"{base}: JSON {name} {got!r} != CSV {want!r}")
    digest = sha256(model_path)
    for name, want in (("CSV model_hash", row["model_hash"]), ("JSON dummy_sha256", str(request.get("dummy_sha256")))):
        if digest != want:
            raise NotReady(f"{base}: dummy model SHA-256 {digest[:12]} != {name} {want[:12]} (not synced yet?)")
    if row["platform"] not in PLATFORMS:
        raise NotReady(f"{base}: unknown platform {row['platform']!r}")
    manifest_path = folder / str(request.get("feature_manifest") or f"features_{row['mel_bins']}/manifest.json")
    if not manifest_path.exists():
        raise NotReady(f"{base}: feature manifest {manifest_path.name} not present yet")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("cache_fingerprint") != request.get("cache_fingerprint"):
        raise NotReady(f"{base}: manifest cache_fingerprint differs from the request")
    if len(manifest.get("mean", [])) != int(request["mel_bins"]):
        raise NotReady(f"{base}: manifest has {len(manifest.get('mean', []))} mel bins, request {request['mel_bins']}")
    return Request(row=dict(row), request=request, model_path=model_path, manifest_path=manifest_path)


def prepare_frontend(req: Request, workdir: Path) -> Dict[str, Any]:
    """Write the trial's ``crest_logmel_norm.h`` and check the model's input quantization."""
    norm = _norm_tables()
    scale, zero_point = norm.model_input_quantization(req.model_path)
    want = req.request.get("input_quantization") or {}
    if not (math.isclose(scale, float(want.get("scale", math.nan)), rel_tol=0, abs_tol=0)
            and zero_point == int(want.get("zero_point", 10 ** 9))):
        raise ValueError(f"model input quantization ({scale!r}, {zero_point}) != request {want}")
    mean, std = norm.load_stats(req.manifest_path)
    mel_bins = int(req.request["mel_bins"])
    if len(mean) != mel_bins:
        raise ValueError(f"manifest has {len(mean)} mel bins, request {mel_bins}")
    # The Slaney filter tables for the request's mel count (CREST_LOGMEL_MELS selects them on the board).
    tables_name = "crest_logmel_tables.h" if mel_bins == 64 else f"crest_logmel_tables_{mel_bins}.h"
    tables = REPO_ROOT / "sketches" / "common" / tables_name
    if not tables.exists():
        raise ValueError(f"no {mel_bins}-mel filter tables ({tables_name})")
    shutil.copyfile(tables, workdir / tables_name)
    header = workdir / "crest_logmel_norm.h"
    header.write_text(norm.render(mean, std, scale, zero_point, {"manifest": req.manifest_path.name,
                                                                 "model": req.model_path.name}), encoding="utf-8")
    return {"norm_header": str(header), "mel_tables": str(workdir / tables_name), "crest_logmel_mels": mel_bins,
            "input_scale": scale, "input_zero_point": zero_point}


def invalid_reading(inference_s: Optional[float], samples_us) -> str:
    """Why an inference reading cannot be trusted, or ``""``.

    The time must be finite and >= 0. Per-run samples, when a backend returns
    them (the Pi bench does not), must be finite, >= 0 and have that time as
    their median (within 0.5 us).
    """
    if inference_s is None or not math.isfinite(inference_s) or inference_s < 0:
        return f"inference time {inference_s!r} is not a finite time >= 0"
    if samples_us:
        if not all(math.isfinite(v) and v >= 0 for v in samples_us):
            return "per-run samples contain a nonfinite or negative value"
        median = statistics.median(samples_us)
        if abs(median - inference_s * 1e6) > 0.5:
            return f"median of samples {median} us != reported {inference_s * 1e6} us"
    return ""


def hardware_fields(result: hb.BoardResult, req: Request, elapsed_s: float,
                    report_peak_ram: bool = False, power_source: str = "datasheet") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Hardware CSV columns for a board result, and details for the journal.

    ``peak_ram_bytes`` is written only with ``report_peak_ram`` (its scope is not
    agreed with the host yet: MCU static RAM incl. the used arena, Pi RSS growth);
    the value always goes to the journal.
    """
    fields: Dict[str, Any] = {
        "measurement_status": "error", "RAM_pass": "", "peak_ram_bytes": "", "flash_bytes": "",
        "logmel_latency_ms": "", "inference_latency_ms": "", "latency_ms": "", "energy_mj": "",
        "energy_source": "", "measurement_time_s": round(elapsed_s, 3), "measurement_failure_reason": "",
    }
    if result.ram_pass is not None:
        fields["RAM_pass"] = int(result.ram_pass)
    if result.peak_ram_bytes is not None and report_peak_ram:
        fields["peak_ram_bytes"] = int(result.peak_ram_bytes)
    if result.flash_bytes is not None:
        fields["flash_bytes"] = int(result.flash_bytes)
    details: Dict[str, Any] = {"board": result.details, "peak_ram_bytes_measured": result.peak_ram_bytes,
                               "peak_ram_reported": bool(report_peak_ram)}
    if result.status != "ok":
        fields.update(measurement_status=result.status, measurement_failure_reason=result.reason)
        return fields, details
    t = result.inference_s
    problem = invalid_reading(t, result.samples_us)
    if problem:
        # HIL_write.md: invalid, nonfinite, negative or inconsistent readings -> error / invalid_measurement.
        fields.update(measurement_status="error", measurement_failure_reason="invalid_measurement")
        details["invalid"] = problem
        return fields, details
    limit = req.request.get("energy_limit_mj")
    latency = wm.latency_and_energy_fields(
        req.row["platform"], t, float(req.request["L_s"]), float(req.request["S_s"]),
        mel_bins=int(req.request["mel_bins"]), threads=1, power_source=power_source,
        energy_limit_mj=None if limit is None else float(limit))
    details["latency"] = latency.pop("details")
    fields.update(latency)
    return fields, details


RUNTIMES = {
    "RP2040": "TFLM (Chirale_TensorFlowLite 46da2f9, CMSIS-NN generic C) on arduino:mbed_nano@4.6.0, 125 MHz",
    "ESP32-S3": "esp-tflite-micro 1.4.0 + ESP-NN 1.3.2 (esp32 core 3.3.12), 240 MHz, Wi-Fi/BT off",
    "Pi4": "LiteRT (ai-edge-litert 2.3.0) + XNNPACK, performance governor 1.8 GHz",
}


ENERGY_METHODS = {
    "datasheet": ("estimated: streaming mode model (estimate_energy.py), datasheet power ranges "
                  "(board_power.yaml), energy_mj = midpoint of the low/high range"),
    "measured": ("streaming mode model (estimate_energy.py) with INA228 USB-VBUS power where measured "
                 "(board_power_measured.yaml P_* blocks), datasheet (board_power.yaml) for the rest; "
                 "energy_source = measured only if every power value used was measured; "
                 "energy_mj = midpoint of the low/high range"),
}


def method_record(req: Request, result: hb.BoardResult, runs: int, warmup: int, report_peak_ram: bool,
                  power_source: str = "datasheet") -> Dict[str, Any]:
    """How this trial was measured (HIL_write.md step 4), for the journal."""
    platform = req.row["platform"]
    mel_bins = int(req.request["mel_bins"])
    key = {"RP2040": "rp2040", "ESP32-S3": "esp32s3", "Pi4": "rpi4"}[platform]
    entry_name = "threads_1" if mel_bins == 64 else f"threads_1_mel{mel_bins}"
    prep = yaml.safe_load(DEFAULT_PREPROCESSING.read_text(encoding="utf-8"))
    entry = (prep.get("boards", {}).get(key) or {}).get(entry_name) or {}
    return {
        "board": platform,
        "runtime": RUNTIMES[platform],
        "threads": 1,
        "memory_policy": (result.details or {}).get("memory_policy",
                                                    "LiteRT process memory (RAM_pass = model loaded and ran)"),
        "ram_pass_scope": ("model + runtime + streaming front end (FRONTEND_OVERHEAD_BYTES) <= board limit"
                           if platform != "Pi4" else "model loaded and ran (front end negligible vs 4 GiB)"),
        "repetitions": {"timed_runs": runs, "warmup_runs": warmup},
        "aggregation": f"inference = median of {runs} timed invoke() runs after {warmup} warm-up runs",
        "frontend_latency": {
            "method": ("per-board log-mel table, not timed per trial (the front end does not depend on the model): "
                       f"analysis_scripts/energy/preprocessing.yaml boards.{key}.{entry_name}.window_s[L]"),
            "source": " ".join(str(entry.get("source", "")).split()),
        },
        "power_source": power_source,
        "energy_method": ENERGY_METHODS[power_source],
        "latency_rule": "latency_ms = whole-window log-mel + inference <= 1000 * S_s",
        "peak_ram_reported": report_peak_ram,
    }


class Worker:
    """Poll one run folder and measure each pending request once."""

    def __init__(self, folder: Path, protocol: ModuleType, backends: Mapping[str, hb.Backend], workdir: Path,
                 runs: int = DEFAULT_RUNS, warmup: int = DEFAULT_WARMUP,
                 sink_factory: Optional[Callable[[ModuleType, Path, str], ResultSink]] = None,
                 report_peak_ram: bool = False,
                 board_present: Optional[Callable[[str], bool]] = None,
                 recover_wait_s: float = RECOVER_WAIT_S, recover_poll_s: float = 1.0,
                 power_sources: Optional[Mapping[str, str]] = None):
        self.folder = Path(folder)
        self.protocol = protocol
        self.backends = dict(backends)
        self.workdir = Path(workdir)
        self.runs, self.warmup = runs, warmup
        self.sink_factory = sink_factory or CsvReportSink
        self.report_peak_ram = report_peak_ram
        self._skipped_run: Optional[str] = None
        # Guard 2: USB boards that did not come back after a failure.
        self.board_present = board_present or (lambda platform: hb.find_port(platform) is not None)
        self.recover_wait_s, self.recover_poll_s = recover_wait_s, recover_poll_s
        self.quarantined: Dict[str, Dict[str, Any]] = {}
        self.done: Set[Tuple[str, str, str]] = set()
        self.journal = self.workdir / "worker_journal.jsonl"
        self.power_sources = dict(DEFAULT_POWER_SOURCES if power_sources is None else power_sources)
        # Boards held by another process (leftover bench, port open elsewhere): not dispatched to.
        self.busy: Dict[str, Dict[str, Any]] = {}

    def _log(self, event: str, **values: Any) -> None:
        self.workdir.mkdir(parents=True, exist_ok=True)
        entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **values}
        with self.journal.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")
        LOG.info("%s %s", event, {k: v for k, v in values.items() if k != "details"})

    def startup_checks(self) -> Dict[str, Any]:
        """Warn (never delete or kill) about stray temp files and boards held by other processes."""
        found: Dict[str, Any] = {}
        if self.folder.is_dir():
            # nas/protocol.py atomic() writes NamedTemporaryFile "tmp*" next to report.csv; a kill
            # between write and replace leaves one behind. Harmless to the CSV; Drive syncs it.
            stray = sorted(p.name for p in self.folder.glob("tmp*") if p.is_file())
            if stray:
                found["stray_tmp_files"] = stray
                LOG.warning("WARNING: %d stray temp file(s) in %s (left by an interrupted atomic write?): %s. "
                            "Not deleted; remove them by hand once no host or worker is writing.",
                            len(stray), self.folder, ", ".join(stray))
                self._log("stray_tmp_files", folder=str(self.folder), files=stray)
        for platform, backend in self.backends.items():
            if self._board_busy(platform, backend):
                found.setdefault("busy", []).append(platform)
        return found

    def _board_busy(self, platform: str, backend: Optional[hb.Backend] = None) -> bool:
        """True (with a warning on each change) while another process holds ``platform``'s board."""
        backend = backend or self.backends.get(platform)
        info = backend.busy() if backend is not None else None
        if info:
            if self.busy.get(platform) != info:
                pids = [e["pid"] for e in info.get("leftover_benches", []) + info.get("port_holders", [])]
                LOG.warning("WARNING: %s is busy (port %s held by pid(s) %s; leftover bench from a killed "
                            "worker?). Not dispatching to it until it is free; the pending row is left "
                            "untouched. Stop those processes or wait for them to exit.",
                            platform, info.get("port"), pids)
                self._log("board_busy", platform=platform, busy=info)
            self.busy[platform] = info
            return True
        if platform in self.busy:
            self._log("board_free", platform=platform, was=self.busy.pop(platform))
        return False

    def config(self) -> Optional[Dict[str, Any]]:
        """config.txt, or None if not present yet."""
        path = self.folder / "config.txt"
        if not path.exists():
            return None
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    def run_id(self) -> Optional[str]:
        """Run ID from config.txt, or None if not present yet."""
        config = self.config()
        return None if config is None else str(config["run_id"])

    def is_hil_study(self, config: Mapping[str, Any]) -> bool:
        """HIL_write.md: run only for settings.environment.measurement == HIL (proxy studies
        write their own results, and the worker must not race them)."""
        mode = ((config.get("settings") or {}).get("environment") or {}).get("measurement")
        if mode != "HIL" and self._skipped_run != config.get("run_id"):
            self._skipped_run = config.get("run_id")
            self._log("not_hil_study", run_id=config.get("run_id"), measurement=mode)
        return mode == "HIL"

    def poll_once(self) -> Optional[CommitOutcome]:
        """Handle at most one pending request; return the commit outcome if one was measured."""
        config = self.config()
        if config is None or not self.is_hil_study(config):
            return None
        run_id = str(config["run_id"])
        report = self.protocol.Report(self.folder, run_id)
        try:
            rows = report.read()
        except self.protocol.Conflict as exc:
            self._log("csv_unreadable", error=str(exc))
            return None
        row = pending_row(rows)
        if row is None:
            return None
        identity = (row["run_id"], row["trial_num"], row["attempt_id"])
        if identity in self.done:
            return None
        try:
            req = verify_request(self.folder, row)
        except NotReady as exc:
            self._log("not_ready", trial=row["trial_num"], attempt=row["attempt_id"], reason=str(exc))
            return None
        if self._board_busy(req.row["platform"]):
            # Not this model's fault: no result is written, the row stays pending (retried next poll).
            return None
        return self.measure(req, run_id)

    def measure(self, req: Request, run_id: str) -> CommitOutcome:
        """Measure one verified request and commit the result."""
        self.done.add(req.identity)
        trial_dir = self.workdir / f"trial_{int(req.row['trial_num']):03}_{req.row['attempt_id'][:8]}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        platform = req.row["platform"]
        self._log("measure_start", trial=req.row["trial_num"], attempt=req.row["attempt_id"], platform=platform)
        started = time.monotonic()
        try:
            frontend = prepare_frontend(req, trial_dir)
            backend = self.backends.get(platform)
            if platform in self.quarantined and not self._released(platform):
                result = hb.BoardResult("error", "connection_error", details={
                    "worker_reason": "board_quarantined", "quarantine": self.quarantined[platform],
                    "error": f"{platform} did not come back on USB after an earlier failure; not dispatched"})
            elif backend is None:
                result = hb.BoardResult("error", "deployment_error",
                                        details={"worker_reason": "no_backend", "error": f"no backend configured for {platform}"})
            else:
                result = backend.measure(hb.Trial(platform, int(req.row["trial_num"]), req.row["attempt_id"],
                                                  req.model_path, req.request, trial_dir), self.runs, self.warmup)
        except (ValueError, KeyError) as exc:  # request and model disagree (input quantization, fields)
            frontend = {}
            result = hb.BoardResult("error", "deployment_error",
                                    details={"worker_reason": "request_mismatch", "error": f"{type(exc).__name__}: {exc}"})
        except Exception as exc:  # a worker bug must not stop the loop
            frontend = {}
            result = hb.BoardResult("error", "deployment_error",
                                    details={"worker_reason": "worker_exception", "error": f"{type(exc).__name__}: {exc}"})
        self._log_serial_recovery(platform, result, req)
        self._check_recovery(platform, result, req)
        power_source = self.power_sources.get(platform, "datasheet")
        fields, details = hardware_fields(result, req, time.monotonic() - started, self.report_peak_ram, power_source)
        details["frontend"] = frontend
        details["method"] = method_record(req, result, self.runs, self.warmup, self.report_peak_ram, power_source)
        outcome = self.sink_factory(self.protocol, self.folder, run_id).commit(req.row, fields)
        self._log("measure_done", trial=req.row["trial_num"], attempt=req.row["attempt_id"], platform=platform,
                  outcome=outcome.outcome, outcome_detail=outcome.detail, fields=fields, details=details)
        return outcome

    SERIAL_RECOVERY_EVENTS = {"resumed": "dut_resumed_after_reboot", "resume_failed": "dut_resume_failed",
                              "reconnect_failed": "dut_reconnect_failed", "reconnected": "dut_reconnected"}

    def _log_serial_recovery(self, platform: str, result: hb.BoardResult, req: Request) -> None:
        """Journal what the bench did after the board dropped off USB mid-measurement."""
        recovery = (result.details or {}).get("serial_recovery")
        if recovery:
            self._log(self.SERIAL_RECOVERY_EVENTS.get(recovery.get("outcome"), "dut_serial_recovery"),
                      platform=platform, trial=req.row["trial_num"], attempt=req.row["attempt_id"],
                      status=result.status, reason=result.reason, recovery=recovery)

    def _check_recovery(self, platform: str, result: hb.BoardResult, req: Request) -> None:
        """Guard 2: after an MCU failure, the board must reappear on USB, else quarantine it with an alert."""
        if platform not in hb.USB_IDS or result.status != "error" or result.reason not in RECOVERY_CHECK_REASONS:
            return
        if (result.details or {}).get("worker_reason") == "board_quarantined":
            return
        deadline = time.monotonic() + self.recover_wait_s
        while True:
            if self.board_present(platform):
                self._log("board_recovered_after_failure", platform=platform, trial=req.row["trial_num"],
                          reason=result.reason)
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(self.recover_poll_s)
        self.quarantined[platform] = {"since": time.strftime("%Y-%m-%dT%H:%M:%S"), "trial": req.row["trial_num"],
                                      "attempt": req.row["attempt_id"], "reason": result.reason,
                                      "waited_s": self.recover_wait_s}
        LOG.error("ALERT: %s did not come back on USB within %.0f s after %s (trial %s); no more trials are "
                  "dispatched to it until it reappears. Power-cycle or replug it.", platform, self.recover_wait_s,
                  result.reason, req.row["trial_num"])
        self._log("ALERT_board_unavailable", platform=platform, **self.quarantined[platform])

    def _released(self, platform: str) -> bool:
        """A quarantined board that is back on USB is released (logged)."""
        if self.board_present(platform):
            self._log("board_released", platform=platform, quarantine=self.quarantined.pop(platform))
            return True
        return False

    def run(self, poll_s: float = 2.0, idle_exit_s: Optional[float] = None, max_measurements: Optional[int] = None):
        """Poll until stopped (or idle for ``idle_exit_s``, or after ``max_measurements``)."""
        self.startup_checks()
        measured, idle_since = 0, time.monotonic()
        while True:
            outcome = self.poll_once()
            if outcome is not None:
                measured += 1
                idle_since = time.monotonic()
                if max_measurements is not None and measured >= max_measurements:
                    return measured
            elif idle_exit_s is not None and time.monotonic() - idle_since > idle_exit_s:
                return measured
            time.sleep(poll_s)


def build_backends(args: argparse.Namespace) -> Dict[str, hb.Backend]:
    """Backends from the command line (all mocked with --mock)."""
    if args.mock:
        text = Path(args.mock).read_text(encoding="utf-8")
        script = yaml.safe_load(text)
        mock = hb.MockBackend(script)
        return {p: mock for p in PLATFORMS}
    cache = None if args.no_build_cache else args.build_cache
    backends: Dict[str, hb.Backend] = {
        "RP2040": hb.McuBackend("RP2040", port=args.rp2040_port, build_cache=cache,
                                bench_timeout_s=args.rp2040_bench_timeout_s),
        "ESP32-S3": hb.McuBackend("ESP32-S3", port=args.esp32_port, build_cache=cache,
                                  bench_timeout_s=args.esp32_bench_timeout_s),
    }
    if args.pi_host:
        backends["Pi4"] = hb.Pi4Backend(args.pi_host, user=args.pi_user, python=args.pi_python,
                                        attempts=args.pi_attempts, backoff_s=args.pi_backoff_s)
    return backends


def parse_args(argv=None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="Shared run folder (config.txt, report.csv, trial files).")
    parser.add_argument("--protocol", type=Path, default=None,
                        help="The host's nas/protocol.py (default: $CREST_NAS_PROTOCOL or $CREST_NAS_REPO/nas/protocol.py).")
    parser.add_argument("--workdir", type=Path, default=None,
                        help="Local worker scratch + journal (default: analysis_scripts/hil_worker/results/<run_dir name>; "
                             "kept out of the shared folder so Drive never syncs it).")
    parser.add_argument("--mock", type=Path, default=None, help="Mock-board script (JSON/YAML) instead of real boards.")
    parser.add_argument("--rp2040-port", default=None, help="Default: found by USB ID 2341:005e.")
    parser.add_argument("--esp32-port", default=None, help="Default: found by USB ID 303a:1001.")
    parser.add_argument("--pi-host", default=None)
    parser.add_argument("--pi-user", default=None)
    parser.add_argument("--pi-python", default="crest-litert/bin/python")
    parser.add_argument("--build-cache", type=Path, default=hb.DEFAULT_BUILD_CACHE,
                        help="Persistent MCU build directory reused across trials and runs "
                             "(default: analysis_scripts/hil_worker/results/build_cache).")
    parser.add_argument("--no-build-cache", action="store_true",
                        help="Stage and build every MCU trial in a fresh directory (slower; for comparison).")
    parser.add_argument("--report-peak-ram", action="store_true",
                        help="Fill peak_ram_bytes (MCU: static RAM incl. the used arena; Pi: runner RSS growth). "
                             "Default: blank until the scope is agreed with the host; always in the journal.")
    parser.add_argument("--recover-wait-s", type=float, default=RECOVER_WAIT_S,
                        help="After an MCU failure, how long the board's USB ID may take to reappear before it is "
                             "quarantined (alert; no more trials until it is back).")
    parser.add_argument("--rp2040-bench-timeout-s", type=float, default=hb.BENCH_TIMEOUT_S["RP2040"],
                        help="Kill an RP2040 bench run (compile + upload + runs) after this long -> "
                             "error/device_timeout. Keep it under the host's measurement_timeout_s.")
    parser.add_argument("--esp32-bench-timeout-s", type=float, default=hb.BENCH_TIMEOUT_S["ESP32-S3"],
                        help="The same for the ESP32-S3 (each internal-SRAM / PSRAM attempt).")
    parser.add_argument("--datasheet-power", action="store_true",
                        help="Energy from the datasheet power ranges (board_power.yaml) for every board. "
                             "Default: ESP32-S3 from the INA228 measurements (board_power_measured.yaml), "
                             "RP2040 and Pi4 from the datasheet.")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--pi-attempts", type=int, default=4, help="SSH attempts per Pi request before connection_error.")
    parser.add_argument("--pi-backoff-s", type=float, nargs="+", default=[2.0, 5.0, 10.0],
                        help="Wait before each Pi retry (seconds).")
    parser.add_argument("--poll-s", type=float, default=2.0)
    parser.add_argument("--idle-exit-s", type=float, default=None, help="Exit after this long without a request.")
    parser.add_argument("--max-measurements", type=int, default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """Run the worker."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    protocol = nas_protocol.load_protocol(args.protocol)
    workdir = args.workdir or DEFAULT_WORK_ROOT / args.run_dir.resolve().name
    worker = Worker(args.run_dir, protocol, build_backends(args), workdir, runs=args.runs, warmup=args.warmup,
                    report_peak_ram=args.report_peak_ram, recover_wait_s=args.recover_wait_s,
                    power_sources={p: "datasheet" for p in PLATFORMS} if args.datasheet_power else None)
    LOG.info("worker: run_dir=%s protocol=%s workdir=%s backends=%s power=%s", args.run_dir, protocol.LOADED_FROM,
             workdir, sorted(worker.backends), worker.power_sources)
    worker.run(args.poll_s, args.idle_exit_s, args.max_measurements)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
