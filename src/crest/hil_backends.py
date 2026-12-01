# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Board backends for the NAS hardware worker.

Each backend measures one dummy model and returns a :class:`BoardResult`:

- whether it fits (``ram_pass``), its RAM / flash;
- the median inference time over ``runs`` timed invocations after ``warmup``;
- or a terminal failure with the integration guide's reason token.

Log-mel time and energy are added later by
:func:`crest.worker_measurement.latency_and_energy_fields`.

- :class:`McuBackend` (RP2040, ESP32-S3) stages the ``.tflite`` with
  ``analysis_scripts/rp2040_latency_bench/stage_tflite_candidate.py`` and runs
  ``run_rp2040_latency_bench.py`` once per arena size. The arena grows on
  ``arena_too_small`` up to the RAM limit; the ESP32-S3 then falls back to a
  PSRAM arena. Every trial is staged into ONE persistent candidate directory
  per board (``build_cache``), so arduino-cli keeps its build path
  (``<candidate>/.arduino-build/<fqbn>_<flags hash>``). The core and the
  TFLM / Chirale library objects are reused, and only the restaged sketch and
  ``model.cc`` recompile. The compile flags (run counts, board options) are the
  same for every trial; a flag change gets its own build path.
  ``build_cache=None`` restores a fresh directory per trial.
- :class:`Pi4Backend` copies the model to the Pi and times it with the Pi
  bench's ``bench_one`` at 1 thread, after checking the ``performance``
  governor (it never changes it).
- :class:`MockBackend` returns scripted results, for testing the worker
  without hardware.

Failure reasons follow Ping-Hung's HIL_write.md (crest_integration 22e7eaa):
``ram_limit``, ``flash_limit``, ``unsupported_operator`` are ``infeasible``;
``compile_error``, ``deployment_error``, ``inference_error``,
``device_timeout``, ``connection_error`` are ``error``. The raw bench reason
and any finer worker cause go to the journal (``bench_reason``,
``worker_reason``).
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import logging
import re
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "analysis_scripts" / "rp2040_latency_bench"
PI_BENCH_DIR = REPO_ROOT / "analysis_scripts" / "rpi4_latency_bench"
BENCH_SCRIPT = BENCH_DIR / "run_rp2040_latency_bench.py"

# Ops the boards' latency sketch can execute (sketches/crest_inference_latency.ino).
# The ESP32 set must equal the sketch's MicroMutableOpResolver (checked by a test);
# the RP2040 uses Chirale's AllOpsResolver, of which these are the ones the NAS can emit.
NAS_OPS = frozenset({"CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "ADD", "MEAN", "MAX_POOL_2D", "SOFTMAX",
                     "RESHAPE", "RELU", "QUANTIZE"})
ESP32_OPS = frozenset({"ADD", "CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "MAX_POOL_2D", "MEAN", "PACK",
                       "QUANTIZE", "REDUCE_MAX", "RELU", "RESHAPE", "SHAPE", "SOFTMAX", "STRIDED_SLICE"})
RP2040_OPS = NAS_OPS | frozenset({"PACK", "REDUCE_MAX", "SHAPE", "STRIDED_SLICE"})

# USB IDs used to find each MCU's serial port.
USB_IDS = {"RP2040": ("2341", "005e"), "ESP32-S3": ("303a", "1001")}
RP2040_STATIC_BASE = 50_512       # static RAM without the arena (memory.md 9)
RP2040_RAM_CAP = 225_000          # CREST max_ram_bytes
ESP32_INTERNAL_MAX_KB = 232       # dram0 link limit with the 14-op sketch (memory.md 17d)
# Most static DRAM that links on the ESP32-S3: 232 KiB linked at 283,476 B,
# 233 KiB overflowed dram0_0_seg by 96 B -> 283,476 + 1,024 - 96.
ESP32_STATIC_DRAM_LIMIT = 284_404
# RAM the deployed streaming pipeline adds besides the model and the runtime
# (front-end buffers, 400-sample PCM history + mic read buffer, int8 feature
# window outside the arena, front-end stack budget), bytes, by (platform, mel
# bins). From analysis_scripts/hil_worker/README.md "Fixed runtime overhead".
FRONTEND_OVERHEAD_BYTES = {("RP2040", 64): 27_348, ("RP2040", 128): 34_068,
                           ("ESP32-S3", 64): 26_324, ("ESP32-S3", 128): 33_044}
ESP32_PSRAM_MAX_KB = 4096
# Wall-clock limit for one bench run (compile + upload + warm-up + timed runs), per board.
# Observed with a warm build cache: ESP32-S3 18-65 s, RP2040 ~30 s; well under the host's
# measurement_timeout_s (120 s in the sample config). A cold RP2040 compile took 316 s:
# warm the cache first (crest.hil_warm_cache) or raise --bench-timeout-s.
BENCH_TIMEOUT_S = {"RP2040": 100.0, "ESP32-S3": 90.0}
# After SIGKILL, how long to wait for the bench process to be reaped (a process in
# uninterruptible USB I/O can outlive SIGKILL for a while).
KILL_REAP_S = 10.0
PESSIMISTIC_MAC_PER_S = 1.0e6
LOG = logging.getLogger("crest.hil_backends")
DEFAULT_BUILD_CACHE = REPO_ROOT / "analysis_scripts" / "hil_worker" / "results" / "build_cache"
CANDIDATE_NAME = "crest_candidate"
# Bench log text that means the board vanished from USB mid-run (pyserial).
SERIAL_DISCONNECT_MARKERS = ("device disconnected", "device reports readiness to read but returned no data",
                             "[Errno 5] Input/output error", "could not open port")  # constant, so the .ino name and the build path stay the same


@dataclass
class BoardResult:
    """One board measurement, before log-mel and energy are added."""

    status: str                       # "ok", "infeasible" or "error"
    reason: str = ""                  # guide token when not ok
    ram_pass: Optional[bool] = None
    peak_ram_bytes: Optional[int] = None
    flash_bytes: Optional[int] = None
    inference_s: Optional[float] = None
    samples_us: List[float] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Trial:
    """What a backend needs to know about one request."""

    platform: str
    trial_num: int
    attempt_id: str
    model_path: Path
    request: Mapping[str, Any]
    workdir: Path


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL the process group led by ``proc`` (bench, arduino-cli, esptool, ...) and reap it."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=KILL_REAP_S)
    except subprocess.TimeoutExpired:
        LOG.error("bench process %d did not exit %.0f s after SIGKILL (stuck in USB I/O?)", proc.pid, KILL_REAP_S)


def run_in_group(cmd: Sequence[str], timeout_s: Optional[float], **kwargs: Any) -> Optional[int]:
    """Run ``cmd`` in its own process group; return its exit code, or ``None`` on timeout.

    On timeout, and on any exception while waiting (Ctrl+C included: the child's
    own group no longer receives the terminal's SIGINT), the whole group is
    killed. A ``kill -9`` of the worker cannot do this; leftover benches are
    found at startup instead (:func:`leftover_benches`).
    """
    proc = subprocess.Popen(list(cmd), start_new_session=True, **kwargs)
    try:
        return proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        return None
    except BaseException:
        _kill_group(proc)
        raise


def _proc_entries() -> List[Tuple[int, Path]]:
    """``(pid, /proc/pid)`` for every process (empty where there is no /proc)."""
    root = Path("/proc")
    if not root.is_dir():
        return []
    return [(int(d.name), d) for d in root.iterdir() if d.name.isdigit()]


def _cmdline(proc_dir: Path) -> List[str]:
    try:
        raw = (proc_dir / "cmdline").read_bytes()
    except OSError:
        return []
    return [part.decode(errors="replace") for part in raw.split(b"\0") if part]


def port_holders(port: str) -> List[Dict[str, Any]]:
    """Other processes that have ``port`` open (``/proc/*/fd``), as ``{"pid", "cmdline"}``."""
    try:
        target = os.path.realpath(port)
    except OSError:
        return []
    holders = []
    for pid, proc_dir in _proc_entries():
        if pid == os.getpid():
            continue
        try:
            fds = list((proc_dir / "fd").iterdir())
        except OSError:
            continue  # gone, or not ours to inspect
        for fd in fds:
            try:
                if os.path.realpath(os.readlink(fd)) == target:
                    holders.append({"pid": pid, "cmdline": " ".join(_cmdline(proc_dir))})
                    break
            except OSError:
                continue
    return holders


def leftover_benches(board: str, port: Optional[str] = None) -> List[Dict[str, Any]]:
    """Running latency-bench processes for ``board`` (or ``port``), e.g. left by a killed worker."""
    found = []
    for pid, proc_dir in _proc_entries():
        if pid == os.getpid():
            continue
        args = _cmdline(proc_dir)
        if not any(Path(a).name == BENCH_SCRIPT.name for a in args):
            continue
        pairs = dict(zip(args, args[1:]))
        if pairs.get("--board") == board or (port and pairs.get("--port") == port):
            found.append({"pid": pid, "cmdline": " ".join(args)})
    return found


def _load(path: Path, name: str) -> ModuleType:
    """Import a script that is not part of a package."""
    for extra in (str(path.parent), str(REPO_ROOT / "src")):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


def model_ops(model_path: Path) -> FrozenSet[str]:
    """Builtin operator names in a ``.tflite`` (flatbuffer only, no TF runtime)."""
    norm = _load(REPO_ROOT / "analysis_scripts" / "rp2040_logmel" / "export_logmel_norm_tables.py",
                 "crest_export_logmel_norm_tables")
    schema = norm._tflite_schema()
    names = {v: k for k, v in schema.BuiltinOperator.__dict__.items() if not k.startswith("_")}
    model = schema.Model.GetRootAsModel(Path(model_path).read_bytes(), 0)
    ops = set()
    for i in range(model.OperatorCodesLength()):
        code = model.OperatorCodes(i)
        ops.add(names.get(max(code.BuiltinCode(), code.DeprecatedBuiltinCode()), "CUSTOM"))
    return frozenset(ops)


def find_port(platform: str) -> Optional[str]:
    """Serial port of the attached board with this platform's USB VID:PID, if any."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return None
    vid, pid = USB_IDS[platform]
    for port in list_ports.comports():
        if port.vid is not None and f"{port.vid:04x}" == vid and f"{port.pid:04x}" == pid:
            return port.device
    return None


TFLM_MISSING_RE = re.compile(r"missing:\s*(\d+)")
ARENA_MARGIN_KB = 4


def tflm_missing_bytes(result: Mapping[str, Any]) -> Optional[int]:
    """TFLM's "Failed to resize buffer ... missing: N" from an attempt's results file, if any."""
    path = result.get("path")
    if not path or not Path(path).exists():
        return None
    found = TFLM_MISSING_RE.findall(Path(path).read_text(encoding="utf-8", errors="replace"))
    return int(found[-1]) if found else None


def serial_recovery(text: str) -> Optional[Dict[str, Any]]:
    """What the bench's reconnect path did (hil_protocol markers in a results file), or None.

    ``outcome``: ``resumed`` (the board rebooted, START was resent, the second
    run finished), ``resume_failed`` (with ``reason``: ``rebooted_again`` or
    ``disconnected_again``), ``reconnect_failed`` (the port never came back) or
    ``reconnected`` (back without a reboot).
    """
    if "HIL_SERIAL_DISCONNECT" not in text:
        return None
    info: Dict[str, Any] = {"disconnects": text.count("HIL_SERIAL_DISCONNECT"),
                            "rebooted": "HIL_DUT_REBOOTED" in text, "start_resent": "HIL_START_RESENT" in text}
    failed = re.search(r"HIL_RESUME_FAILED reason=(\w+)", text)
    if failed:
        info.update(outcome="resume_failed", reason=failed.group(1))
    elif "HIL_SERIAL_RECONNECT_FAILED" in text:
        info["outcome"] = "reconnect_failed"
    elif info["start_resent"]:
        info["outcome"] = "resumed"
    else:
        info["outcome"] = "reconnected"
    return info


def next_arena_kb(arena_kb: int, missing: Optional[int], step_kb: int) -> int:
    """Arena for the next attempt: current + TFLM's missing bytes + a margin, or + step_kb."""
    if missing:
        return arena_kb + math.ceil(missing / 1024) + ARENA_MARGIN_KB
    return arena_kb + step_kb


class Backend:
    """Interface."""

    def measure(self, trial: Trial, runs: int, warmup: int) -> BoardResult:
        """Measure one model."""
        raise NotImplementedError

    def busy(self) -> Optional[Dict[str, Any]]:
        """Why the board cannot take a trial now (port held, leftover bench), or ``None``."""
        return None


class McuBackend(Backend):
    """Nano RP2040 Connect or XIAO ESP32-S3 through the latency bench."""

    def __init__(self, platform: str, port: Optional[str] = None, arena_step_kb: Optional[int] = None,
                 build_cache: Optional[Path] = DEFAULT_BUILD_CACHE, bench_timeout_s: Optional[float] = None):
        if platform not in USB_IDS:
            raise ValueError(f"not an MCU platform: {platform}")
        self.platform = platform
        self.port = port
        self.board = "rp2040" if platform == "RP2040" else "xiao_esp32s3"
        self.supported = RP2040_OPS if platform == "RP2040" else ESP32_OPS
        self.arena_step_kb = arena_step_kb or (8 if platform == "RP2040" else 32)
        self.build_cache = Path(build_cache) if build_cache is not None else None
        self.bench_timeout_s = float(bench_timeout_s) if bench_timeout_s else BENCH_TIMEOUT_S[platform]

    def busy(self) -> Optional[Dict[str, Any]]:
        """A leftover bench for this board, or another process holding its serial port."""
        port = self.port or find_port(self.platform)
        benches = leftover_benches(self.board, port)
        holders = port_holders(port) if port else []
        if not benches and not holders:
            return None
        return {"platform": self.platform, "port": port, "leftover_benches": benches, "port_holders": holders}

    def _start_arena_kb(self, estimate: int) -> int:
        if self.platform == "RP2040":
            return max(math.ceil(estimate / 1024), math.ceil(estimate * 1.1 / 1024))
        # ESP-NN needs 1.0-2.7x the RP2040 estimate (memory.md 17e); start at 2.2x.
        return min(ESP32_INTERNAL_MAX_KB, math.ceil(estimate * 2.2 / 1024) + 4)

    def _attempt(self, candidate: Path, info: Dict[str, Any], arena_kb: int, memory: str, runs: int, warmup: int,
                 port: str, out_dir: Path) -> Dict[str, Any]:
        bench = _load(BENCH_SCRIPT, "crest_run_rp2040_latency_bench")
        output = out_dir / f"{self.board}_a{arena_kb}_{memory}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
        timeout = max(60, math.ceil((warmup + runs) * info["total_macs"] / PESSIMISTIC_MAC_PER_S * 1.5) + 30)
        cmd = [sys.executable, str(BENCH_SCRIPT), "--candidate-dir", str(candidate), "--port", port,
               "--window-size", str(info["window"]), "--num-channels", str(info["channels"]),
               "--arena-kb", str(arena_kb), "--runs", str(runs), "--warmup", str(warmup),
               "--serial-timeout-s", str(timeout), "--output", str(output), "--board", self.board,
               "--arena-memory", memory]
        log = output.with_suffix(".log")
        started = time.monotonic()
        with log.open("w", encoding="utf-8") as handle:
            code = run_in_group(cmd, self.bench_timeout_s, cwd=REPO_ROOT, stdout=handle, stderr=subprocess.STDOUT)
        wall_s = time.monotonic() - started
        if code is None:
            LOG.error("%s bench exceeded %.0f s (arena %d KiB, %s); process group killed", self.platform,
                      self.bench_timeout_s, arena_kb, memory)
            return {"status": "error", "reason": "bench_timeout", "timeout_s": self.bench_timeout_s,
                    "path": str(output), "log": str(log), "wall_s": wall_s}
        if not output.exists():
            text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
            # The bench died without a results file. A serial disconnect is a transport failure.
            disconnected = any(marker in text for marker in SERIAL_DISCONNECT_MARKERS)
            return {"status": "infeasible", "reason": "serial_disconnected" if disconnected else "no_results_file",
                    "path": str(output), "log": str(log), "wall_s": wall_s}
        parsed = bench.parse_results_file(output)
        text = output.read_text(encoding="utf-8")
        recovery = serial_recovery(text)
        if recovery:
            parsed["serial_recovery"] = recovery
        if parsed.get("status") != "ok" and ("HIL_SERIAL_RECONNECT_FAILED" in text or "HIL_RESUME_FAILED" in text):
            # The board dropped off USB mid-run and never came back (hil_protocol reconnect gave up),
            # or it rebooted / dropped again after START was resent once.
            parsed["reason"] = "serial_disconnected"
        upload = re.findall(r"upload_s=([0-9.]+)", text)
        parsed.update(log=str(log), wall_s=wall_s, upload_s=float(upload[-1]) if upload else None)
        return parsed

    def _stage(self, trial: Trial, stage: ModuleType) -> Path:
        """Stage the trial's model into the persistent candidate dir (or a fresh per-trial one)."""
        if self.build_cache is None:
            candidate = trial.workdir / f"{self.board}_candidate"
            if candidate.exists():
                shutil.rmtree(candidate)
        else:
            candidate = self.build_cache / self.board / CANDIDATE_NAME
            candidate.mkdir(parents=True, exist_ok=True)
            # Drop the previous trial's sources, keep arduino-cli's build path.
            for item in candidate.iterdir():
                if item.name == ".arduino-build":
                    continue
                shutil.rmtree(item) if item.is_dir() else item.unlink()
        stage.stage(trial.model_path, candidate)
        shutil.copyfile(candidate / "candidate.json", trial.workdir / f"{self.board}_candidate.json")
        return candidate

    def warm(self, model_path: Path, runs: int, warmup: int, memories: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
        """Build ``model_path`` into the build cache, compile only, with the worker's flags.

        Fills the same build paths a trial uses (same candidate directory, run
        counts and board options; the ESP32-S3 also gets its PSRAM-arena build),
        so the next trial only recompiles the sketch and ``model.cc``. No board is
        needed.
        """
        if self.build_cache is None:
            raise ValueError("warm() needs a build cache")
        memories = list(memories or (["internal_sram"] if self.platform == "RP2040" else ["internal_sram", "psram"]))
        stage = _load(BENCH_DIR / "stage_tflite_candidate.py", "crest_stage_tflite_candidate")
        analyze = _load(BENCH_DIR / "analyze_tflite_memory.py", "crest_analyze_tflite_memory")
        lock_path = self.build_cache / f"{self.board}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        results = []
        with lock_path.open("a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            work = self.build_cache / f"{self.board}_warm"
            work.mkdir(parents=True, exist_ok=True)
            candidate = self._stage(Trial(self.platform, 0, "warm", Path(model_path), {}, work), stage)
            info = analyze.analyze_tflite(candidate)
            arena_kb = self._start_arena_kb(info["arena_estimate_bytes"])
            for memory in memories:
                output = work / f"warm_{memory}.txt"
                started = time.monotonic()
                cmd = [sys.executable, str(BENCH_SCRIPT), "--candidate-dir", str(candidate), "--board", self.board,
                       "--window-size", str(info["window"]), "--num-channels", str(info["channels"]),
                       "--arena-kb", str(arena_kb), "--runs", str(runs), "--warmup", str(warmup),
                       "--arena-memory", memory, "--compile-only", "--output", str(output)]
                with output.with_suffix(".log").open("w", encoding="utf-8") as log:
                    # Compile only (no board): no time limit, but its own group, killed on Ctrl+C.
                    run_in_group(cmd, None, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT)
                text = output.read_text(encoding="utf-8") if output.exists() else ""
                results.append({"board": self.board, "memory": memory, "compiled": "status=compiled" in text,
                                "wall_s": round(time.monotonic() - started, 1), "log": str(output.with_suffix(".log"))})
                LOG.info("warmed %s (%s): %s", self.board, memory, results[-1])
        return results

    def measure(self, trial: Trial, runs: int, warmup: int) -> BoardResult:
        unsupported = sorted(model_ops(trial.model_path) - self.supported)
        if unsupported:
            return BoardResult("infeasible", "unsupported_operator", details={"unsupported_ops": unsupported})
        port = self.port or find_port(self.platform)
        if not port:
            return BoardResult("error", "connection_error",
                               details={"error": f"no {self.platform} serial port (USB {':'.join(USB_IDS[self.platform])})"})
        if self.build_cache is None:
            return self._measure(trial, runs, warmup, port)
        lock_path = self.build_cache / f"{self.board}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+") as handle:
            # One user of the board's build cache at a time (two workers must not share it).
            fcntl.flock(handle, fcntl.LOCK_EX)
            return self._measure(trial, runs, warmup, port)

    def _measure(self, trial: Trial, runs: int, warmup: int, port: str) -> BoardResult:
        stage = _load(BENCH_DIR / "stage_tflite_candidate.py", "crest_stage_tflite_candidate")
        analyze = _load(BENCH_DIR / "analyze_tflite_memory.py", "crest_analyze_tflite_memory")
        candidate = self._stage(trial, stage)
        info = analyze.analyze_tflite(candidate)
        out_dir = trial.workdir / "bench"
        out_dir.mkdir(parents=True, exist_ok=True)
        attempts: List[Dict[str, Any]] = []
        plans = [("internal_sram", self._start_arena_kb(info["arena_estimate_bytes"]))]
        largest = {"internal_sram": (RP2040_RAM_CAP - RP2040_STATIC_BASE) // 1024 if self.platform == "RP2040"
                   else ESP32_INTERNAL_MAX_KB, "psram": ESP32_PSRAM_MAX_KB}
        mel_bins = int(trial.request.get("mel_bins", 64)) if trial.request else 64
        overhead = FRONTEND_OVERHEAD_BYTES.get((self.platform, mel_bins))
        if overhead is None:
            raise ValueError(f"no front-end RAM overhead for {self.platform} at {mel_bins} mel bins")
        limit = RP2040_RAM_CAP if self.platform == "RP2040" else ESP32_STATIC_DRAM_LIMIT
        result: Dict[str, Any] = {}
        deployed: Dict[str, Any] = {}
        psram_start_kb = ESP32_INTERNAL_MAX_KB
        while plans:
            memory, arena_kb = plans.pop(0)
            while True:
                result = self._attempt(candidate, info, arena_kb, memory, runs, warmup, port, out_dir)
                missing = tflm_missing_bytes(result)
                attempts.append({k: result.get(k) for k in ("status", "reason", "path", "arena_used_bytes", "wall_s",
                                                            "upload_s", "serial_recovery", "overflow_bytes",
                                                            "overflow_region")}
                                | {"arena_kb": arena_kb, "memory": memory, "tflm_missing_bytes": missing})
                if result.get("reason") == "arena_too_small":
                    # Size the next arena from TFLM's own "missing: N" report (one jump instead of
                    # fixed steps); fall back to the fixed step when the log has no such line.
                    next_kb = next_arena_kb(arena_kb, missing, self.arena_step_kb)
                    if next_kb <= largest[memory]:
                        arena_kb = next_kb
                        continue
                    psram_start_kb = max(ESP32_INTERNAL_MAX_KB, next_kb)
                break
            memory_failure = result.get("reason") in ("arena_too_small", "ram_overflow")
            if result.get("status") == "ok":
                # RAM_pass under the deployed policy: model + runtime + the streaming front end must fit.
                static_ram = int(result.get("ram_bytes") or 0)
                used = int(result.get("arena_used_bytes") or 0)
                internal = static_ram - arena_kb * 1024 + used if memory == "internal_sram" else static_ram
                deployed = {"internal_static_ram_bytes": internal, "frontend_overhead_bytes": overhead,
                            "deployed_internal_ram_bytes": internal + overhead, "limit_bytes": limit,
                            "mel_bins": mel_bins, "fits": internal + overhead <= limit, "memory": memory}
                attempts[-1]["deployed_fit"] = deployed
                if not deployed["fits"]:
                    memory_failure = True
            # ESP32-S3 (agreed with Ping-Hung and Joseph): internal SRAM first, PSRAM fallback.
            # The fallback also applies when the arena fits alone but not with the front end.
            if memory_failure and self.platform == "ESP32-S3" and memory == "internal_sram":
                plans.append(("psram", psram_start_kb))
        details = {"attempts": attempts, "arena_estimate_bytes": info["arena_estimate_bytes"],
                   "memory_policy": ("internal SRAM (arena <= 232 KiB, dram0 link limit) first, then PSRAM"
                                     if self.platform == "ESP32-S3" else
                                     f"internal SRAM, static RAM <= {RP2040_RAM_CAP} B (CREST max_ram_bytes)"),
                   "total_macs": info["total_macs"], "port": port,
                   "build_cache": str(self.build_cache) if self.build_cache is not None else None}
        details["deployed_ram"] = deployed
        if result.get("serial_recovery"):
            details["serial_recovery"] = result["serial_recovery"]
        if result.get("overflow_bytes") is not None:
            # Linker overflow (RAM or flash region), parsed from "region ... overflowed by N bytes".
            details["linker_overflow"] = {"bytes": result["overflow_bytes"], "region": result.get("overflow_region")}
        reason = result.get("reason")
        if result.get("status") == "ok" and not deployed.get("fits", False):
            # The model ran, but model + runtime + front end exceed the board's RAM.
            details.update(bench_reason="frontend_overhead_does_not_fit", memory_location=attempts[-1]["memory"],
                           inference_s_measured=float(result["median_invoke_us"]) / 1e6)
            return BoardResult("infeasible", "ram_limit", ram_pass=False, flash_bytes=result.get("flash_bytes"),
                               details=details)
        if result.get("status") == "ok":
            samples = [float(v) for v in result.get("invoke_us") or []]
            median_us = float(result["median_invoke_us"])
            arena_bytes = int(attempts[-1]["arena_kb"]) * 1024
            used = int(result.get("arena_used_bytes") or 0)
            memory = attempts[-1]["memory"]
            static_ram = int(result.get("ram_bytes") or 0)
            # Internal arena: static RAM minus the unused part of the oversized arena.
            # PSRAM arena: internal static RAM plus the arena actually used (in PSRAM).
            peak = static_ram - arena_bytes + used if memory == "internal_sram" else static_ram + used
            details.update(memory_location=memory, arena_kb=attempts[-1]["arena_kb"], arena_used_bytes=used,
                           static_ram_bytes=static_ram,
                           peak_ram_scope="static RAM incl. the used tensor arena (PSRAM arena added if used)",
                           ram_accounting=("internal arena: static DRAM already includes it; unused part subtracted"
                                           if memory == "internal_sram" else
                                           "PSRAM arena: heap-allocated, not in static DRAM; added once"))
            return BoardResult("ok", ram_pass=True, peak_ram_bytes=peak, flash_bytes=result.get("flash_bytes"),
                               inference_s=median_us / 1e6, samples_us=samples, details=details)
        details.update(bench_reason=reason, memory_location=attempts[-1]["memory"] if attempts else None)
        if reason in ("arena_too_small", "ram_overflow", "psram_alloc_failed"):
            # Confirmed under the board policy: every allowed arena size (and, on the
            # ESP32-S3, the PSRAM arena too) failed to allocate or link.
            return BoardResult("infeasible", "ram_limit", ram_pass=False, flash_bytes=result.get("flash_bytes"),
                               details=details)
        if reason == "flash_overflow":
            return BoardResult("infeasible", "flash_limit", flash_bytes=result.get("flash_bytes"), details=details)
        if reason == "compile_failed":
            return BoardResult("error", "compile_error", details=details)
        if reason == "upload_failed":
            return BoardResult("error", "deployment_error", details=details)
        if reason in ("watchdog_reset", "panic_reset"):
            # The board hung or crashed during the measurement and rebooted (sketch watchdog);
            # HIL_write.md: invocation fails or device resets -> error / inference_error.
            return BoardResult("error", "inference_error", ram_pass=None, flash_bytes=result.get("flash_bytes"),
                               details=details)
        if reason in ("invoke_failed", "warmup_invoke_failed"):
            # The sketch reports invoke failures after AllocateTensors() succeeded, so the fit is confirmed.
            return BoardResult("error", "inference_error", ram_pass=True, flash_bytes=result.get("flash_bytes"),
                               details=details)
        if reason == "serial_disconnected":
            return BoardResult("error", "connection_error", flash_bytes=result.get("flash_bytes"), details=details)
        if reason == "timeout_no_telemetry":
            return BoardResult("error", "device_timeout", flash_bytes=result.get("flash_bytes"), details=details)
        if reason == "bench_timeout":
            # The bench process (compile, upload or measurement) overran --bench-timeout-s and was killed.
            details["bench_timeout_s"] = result.get("timeout_s")
            return BoardResult("error", "device_timeout", details=details)
        # No results file or an unknown bench reason: the bench process itself did not finish.
        return BoardResult("error", "deployment_error", details=details)


class Pi4Backend(Backend):
    """Raspberry Pi 4 over SSH, LiteRT with XNNPACK, 1 thread.

    The Pi sits on a Wi-Fi hotspot that drops for a few seconds now and then,
    so link failures are retried up to ``attempts`` times, waiting
    ``backoff_s[i]`` before retry ``i + 1``:

    - the SSH session / governor probe fails to connect;
    - the model upload (scp) fails;
    - the measurement returns no telemetry.

    Each retry is logged (``crest.hil_backends``) and listed in
    ``details["retries"]``. A governor other than ``performance`` is a
    configuration error and is not retried. Only after the last attempt is
    the request reported as ``connection_error``.
    """

    RETRYABLE_BENCH_REASONS = ("upload_failed", "no_telemetry")

    def __init__(self, host: str, user: Optional[str] = None, python: str = "crest-litert/bin/python",
                 remote_dir: str = "crest_rpi4", threads: int = 1, attempts: int = 4,
                 backoff_s: Sequence[float] = (2.0, 5.0, 10.0), sleep: Callable[[float], None] = time.sleep):
        if threads != 1:
            raise ValueError("the worker measures the Pi at 1 thread only (log-mel timing exists for 1 thread)")
        if attempts < 1:
            raise ValueError("attempts must be >= 1")
        self.host, self.user, self.python, self.remote_dir, self.threads = host, user, python, remote_dir, threads
        self.attempts, self.backoff_s, self.sleep = attempts, tuple(backoff_s), sleep

    def _bench(self) -> ModuleType:
        return _load(PI_BENCH_DIR / "run_rpi4_latency_bench.py", "crest_run_rpi4_latency_bench")

    def _device(self, warmup: int):
        from crest.microcontrollers.raspberry_pi4 import RaspberryPi4Device

        return RaspberryPi4Device(device_options={
            "host": self.host, "user": self.user, "python": self.python, "remote_dir": self.remote_dir,
            "num_threads": self.threads, "xnnpack": True, "warmup_runs": warmup})

    def _wait(self, attempt: int, stage: str, error: str, retries: List[Dict[str, Any]]) -> bool:
        """Log a failed attempt; sleep and return True if another attempt follows."""
        if attempt >= self.attempts:
            return False
        delay = self.backoff_s[min(attempt - 1, len(self.backoff_s) - 1)] if self.backoff_s else 0.0
        retries.append({"attempt": attempt, "stage": stage, "error": error, "retry_in_s": delay})
        LOG.warning("Pi %s failed on attempt %d/%d (%s); retrying in %.1f s", stage, attempt, self.attempts, error,
                    delay)
        self.sleep(delay)
        return True

    def measure(self, trial: Trial, runs: int, warmup: int) -> BoardResult:
        bench = self._bench()
        device = self._device(warmup)
        candidate = trial.workdir / f"pi4_t{trial.trial_num:03}_{trial.attempt_id[:8]}"
        candidate.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(trial.model_path, candidate / "g_model.tflite")
        args = argparse.Namespace(runs=runs, warmup=warmup, threads=self.threads, no_xnnpack=False,
                                  timeout_s=300.0, results_dir=trial.workdir / "bench")
        retries: List[Dict[str, Any]] = []
        attempt = 0
        while True:
            attempt += 1
            session = bench.check_governors(device, "performance")
            if not session.get("ok"):
                if not session.get("error"):
                    return BoardResult("error", "deployment_error",
                                       details={"session": session, "retries": retries, "worker_reason": "governor",
                                                "error": "Pi governor is not performance"})
                if self._wait(attempt, "ssh", session["error"], retries):
                    continue
                return BoardResult("error", "connection_error",
                                   details={"session": session, "retries": retries, "attempts": attempt})
            summary = bench.bench_one(device, candidate, args)
            details = {"session": session, "results_file": summary.get("file"), "flags": summary.get("flags"),
                       "retries": retries, "attempts": attempt,
                       "peak_ram_scope": "LiteRT runner peak RSS increase (model load to last run)"}
            if summary.get("status") == "ok":
                return BoardResult("ok", ram_pass=True, peak_ram_bytes=summary.get("ram_bytes"),
                                   flash_bytes=summary.get("flash_bytes"),
                                   inference_s=float(summary["median_us"]) / 1e6, details=details)
            reason = summary.get("reason") or "unknown"
            if reason in self.RETRYABLE_BENCH_REASONS:
                if self._wait(attempt, reason, reason, retries):
                    continue
                return BoardResult("error", "connection_error", details=details | {"bench_reason": reason})
            return BoardResult("error", "inference_error", details=details | {"bench_reason": reason})


class MockBackend(Backend):
    """Scripted results, by trial number or platform, for testing without hardware.

    ``script`` maps ``"trial:<n>"``, ``"<platform>"`` or ``"default"`` to a dict
    with ``inference_ms`` (median), optional ``ram_pass`` (default true),
    ``peak_ram_bytes``, ``flash_bytes``, ``error`` (an error reason),
    ``infeasible`` (an infeasible reason) and ``delay_s`` (simulated
    measurement time). ``on_measure`` is called with the trial before the
    delay, so tests can play the host (timeout, restart) mid-measurement.
    """

    def __init__(self, script: Mapping[str, Mapping[str, Any]],
                 on_measure: Optional[Callable[[Trial], None]] = None):
        self.script = script  # by reference, so a caller can extend it between requests
        self.on_measure = on_measure
        self.calls: List[Trial] = []

    def measure(self, trial: Trial, runs: int, warmup: int) -> BoardResult:
        self.calls.append(trial)
        spec = (self.script.get(f"trial:{trial.trial_num}") or self.script.get(trial.platform)
                or self.script.get("default"))
        if spec is None:
            return BoardResult("error", "connection_error", details={"mock": "no script entry"})
        if self.on_measure:
            self.on_measure(trial)
        if spec.get("delay_s"):
            time.sleep(float(spec["delay_s"]))
        if spec.get("error"):
            return BoardResult("error", str(spec["error"]), details={"mock": True})
        if spec.get("infeasible"):
            reason = str(spec["infeasible"])
            return BoardResult("infeasible", reason, ram_pass=False if reason == "ram_limit" else None,
                               flash_bytes=spec.get("flash_bytes"), details={"mock": True})
        if not spec.get("ram_pass", True):
            return BoardResult("infeasible", "ram_limit", ram_pass=False, flash_bytes=spec.get("flash_bytes"),
                               details={"mock": True})
        median_ms = float(spec["inference_ms"])
        samples = [median_ms * 1e3] * runs
        return BoardResult("ok", ram_pass=True, peak_ram_bytes=spec.get("peak_ram_bytes", 100_000),
                           flash_bytes=spec.get("flash_bytes", trial.model_path.stat().st_size),
                           inference_s=statistics.median(samples) / 1e6, samples_us=samples,
                           details={"mock": True})
