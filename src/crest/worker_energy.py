# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Energy per window for the NAS hardware worker.

A thin interface over ``analysis_scripts/energy/estimate_energy.py``: the
energy model, the streaming log-mel accounting and every feasibility rule
come from that module's :func:`estimate`, with the power ranges in
``board_power.yaml`` and the log-mel timings in ``preprocessing.yaml``.
Nothing here re-implements a formula.

The default ``streaming`` design computes each log-mel frame as its hop of
audio arrives: the active time is ``t = frame_s + t_inference``, and the
listening power rises to ``P_listen + duty * (P_active - P_listen)`` with
``duty = frame_s / hop_s``. Per window (stride ``S``, window ``L``)::

    S <= L: E = P_active * t + P_listen_eff * (S - t)
    S >  L: E = P_active * t + P_listen_eff * L + P_sleep * (S - L - t)

Power is a ``[low, high]`` range, so the energy is too. Optuna needs one
number: ``energy_mj`` is the midpoint, and ``energy_mj_low`` /
``energy_mj_high`` are returned for logging.

Missing data is an error, never zero: an unknown board, a (board, threads)
or mel count without a measured log-mel timing, or a missing window timing
for the ``naive`` design raises :class:`MissingLogmelTiming` /
:class:`UnknownBoard`. A timing that cannot keep up with the stride raises
:class:`InfeasibleTiming` with the estimator's reason.

``power_source="measured"`` reads ``board_power_measured.yaml`` through the
estimator's :func:`apply_measured`; values without samples fall back to the
datasheet ranges, and ``energy_source`` says which was used.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
ENERGY_DIR = REPO_ROOT / "analysis_scripts" / "energy"
ESTIMATOR_PATH = ENERGY_DIR / "estimate_energy.py"

POWER_SOURCES = ("datasheet", "measured")
# Worker / NAS board names (nas/config.py BOARDS) and estimator keys.
BOARD_ALIASES = {
    "rp2040": "rp2040", "nano_rp2040_connect": "rp2040",
    "esp32-s3": "esp32s3", "esp32s3": "esp32s3", "xiao_esp32s3": "esp32s3",
    "pi4": "rpi4", "rpi4": "rpi4", "raspberry_pi_4": "rpi4",
}


class EnergyError(Exception):
    """Base class for worker energy errors."""


class UnknownBoard(EnergyError, ValueError):
    """The board has no power entry."""


class MissingLogmelTiming(EnergyError, LookupError):
    """No measured log-mel timing for this board, thread count, mel count or window."""


class InfeasibleTiming(EnergyError, ValueError):
    """The timing cannot keep up with the stride (the estimator's feasibility rules)."""


@dataclass(frozen=True)
class WindowEnergy:
    """Energy for one window, in millijoules."""

    energy_mj: float
    energy_mj_low: float
    energy_mj_high: float
    energy_source: str  # "estimated" (any datasheet value used) or "measured"
    power_source: str
    design: str
    board: str
    threads: int
    mel_bins: int
    L_s: float
    S_s: float
    t_inference_s: float
    active_s: float
    listen_duty: float
    power_provenance: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        """Plain dict, for the worker's JSON / CSV logging."""
        return asdict(self)


@lru_cache(maxsize=1)
def estimator() -> ModuleType:
    """``estimate_energy`` loaded from ``analysis_scripts/energy`` (not a package)."""
    spec = importlib.util.spec_from_file_location("crest_estimate_energy", ESTIMATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("crest_estimate_energy", module)
    spec.loader.exec_module(module)
    return module


def board_key(board: str) -> str:
    """Estimator key (``rp2040``, ``esp32s3``, ``rpi4``) for a worker board name."""
    key = BOARD_ALIASES.get(str(board).strip().lower())
    if key is None:
        raise UnknownBoard(f"unknown board {board!r}; known: {sorted(set(BOARD_ALIASES))}")
    return key


@lru_cache(maxsize=4)
def _power(power_source: str, power_path: str, measured_path: str) -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    """Power table and provenance for a source (cached per file set)."""
    ee = estimator()
    power = ee.load_power(Path(power_path))
    if power_source == "datasheet":
        return power, (f"all: datasheet ({Path(power_path).name})",)
    merged, provenance = ee.apply_measured(power, Path(measured_path))
    return merged, tuple(provenance)


@lru_cache(maxsize=8)
def _preprocessing(path: str, mel_bins: int) -> Tuple[float, Dict[Tuple[str, int], Any]]:
    """The estimator's preprocessing table for ``mel_bins``, restricted to entries that state it.

    The estimator counts an entry without ``mel_bins`` as 64-mel; the worker
    does not assume that, so such entries are left out here.
    """
    hop_s, table = estimator().load_preprocessing(Path(path), mel_bins=int(mel_bins))
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    explicit = {(board, int(key.split("_")[1]))
                for board, modes in data["boards"].items() for key, entry in modes.items()
                if not entry.get("pending") and entry.get("mel_bins") is not None
                and int(entry["mel_bins"]) == int(mel_bins)}
    return hop_s, {k: v for k, v in table.items() if k in explicit}


def _uses_only_measured(provenance: Tuple[str, ...], board: str, threads: int, S_s: float, L_s: float,
                        active_s: Optional[float] = None) -> bool:
    """True if every power value this window uses came from measurements.

    With S > L, P_sleep counts only when there is sleep time left (S - L - t > 0), and
    P_mic only when compute overlaps the next window's listening (t > S - L).
    """
    lines = {line.split(":", 1)[0]: line.split(":", 1)[1] for line in provenance}
    names = [f"{board}.active_{threads}" if board == "rpi4" else f"{board}.active", f"{board}.listen"]
    if S_s > L_s:
        t = 0.0 if active_s is None else float(active_s)
        if active_s is None or S_s - L_s - t > 0:
            names.append(f"{board}.sleep")
        if t > S_s - L_s:
            names.append(f"{board}.mic")
    return all(name in lines and "measured" in lines[name] and "not measured" not in lines[name]
               and "no measurement" not in lines[name] for name in names)


def energy_per_window_mj(
    board: str,
    t_inference_s: float,
    L_s: float,
    S_s: float,
    mel_bins: int = 64,
    threads: int = 1,
    design: str = "streaming",
    power_source: str = "datasheet",
    *,
    power_path: Optional[Path] = None,
    measured_path: Optional[Path] = None,
    preprocessing_path: Optional[Path] = None,
) -> WindowEnergy:
    """Energy per window (one stride ``S_s``) for a measured inference time.

    Parameters
    ----------
    board : str
        ``RP2040``, ``ESP32-S3`` or ``Pi4`` (or the estimator's keys).
    t_inference_s : float
        Measured median ``invoke()`` time in seconds, without log-mel.
    L_s, S_s : float
        Window length and stride in seconds (``S_s <= L_s`` overlapping
        windows, ``S_s > L_s`` duty-cycled with sleep).
    mel_bins : int
        Mel bins of the front end; must match a measured log-mel timing.
    threads : int
        Inference threads (Pi 4: 1 or 4; MCUs: 1).
    design : str
        ``streaming`` (default), ``naive`` or ``inference_only``.
    power_source : str
        ``datasheet`` (``board_power.yaml``) or ``measured``
        (``board_power_measured.yaml`` where it has samples).

    Returns
    -------
    WindowEnergy
        ``energy_mj`` (midpoint), ``energy_mj_low``/``energy_mj_high`` and the
        inputs that produced them.

    Raises
    ------
    UnknownBoard, MissingLogmelTiming, InfeasibleTiming, ValueError
    """
    ee = estimator()
    key = board_key(board)
    if design not in ee.DESIGNS:
        raise ValueError(f"unknown design {design!r}; one of {ee.DESIGNS}")
    if power_source not in POWER_SOURCES:
        raise ValueError(f"unknown power_source {power_source!r}; one of {POWER_SOURCES}")
    t = float(t_inference_s)
    L, S = float(L_s), float(S_s)
    if not (math.isfinite(t) and t >= 0):
        raise ValueError(f"t_inference_s must be a finite time >= 0, got {t_inference_s!r}")
    if not (L > 0 and S > 0 and math.isfinite(L) and math.isfinite(S)):
        raise ValueError(f"L_s and S_s must be > 0, got {L_s!r}, {S_s!r}")

    power, provenance = _power(power_source, str(power_path or ee.DEFAULT_POWER),
                               str(measured_path or ee.DEFAULT_MEASURED))
    if key not in power:
        raise UnknownBoard(f"no power entry for board {key!r}")
    try:
        power[key].active_for(int(threads))
    except KeyError as exc:
        raise UnknownBoard(f"{key}: no P_active for threads={threads}") from exc

    preprocessing = None
    if design != "inference_only":
        hop_s, table = _preprocessing(str(preprocessing_path or ee.DEFAULT_PREPROCESSING), int(mel_bins))
        entry = table.get((key, int(threads)))
        if entry is None:
            raise MissingLogmelTiming(f"no measured log-mel timing for {key} threads={threads} with "
                                      f"{mel_bins} mel bins (preprocessing.yaml)")
        if design == "naive" and float(L) not in entry.window_s:
            raise MissingLogmelTiming(f"no measured {L:g} s window log-mel timing for {key} threads={threads}")
        preprocessing = (hop_s, table)

    pair = ee.Pair(model="worker", board=key, threads=int(threads), window_s=L, latency_s=t, status="ok",
                   val_acc=None, val_macro_f1=None)
    result = ee.estimate(pair, L, S, power, None, design, preprocessing)
    if not result.feasible:
        raise InfeasibleTiming(f"{key} threads={threads}, t_inference={t:g} s, L={L:g} s, S={S:g} s, "
                               f"{design}: {result.reason}")
    low, high = result.energy_j["low"] * 1e3, result.energy_j["high"] * 1e3
    measured = power_source == "measured" and _uses_only_measured(provenance, key, int(threads), S, L, result.active_s)
    return WindowEnergy(
        energy_mj=(low + high) / 2.0,
        energy_mj_low=low,
        energy_mj_high=high,
        energy_source="measured" if measured else "estimated",
        power_source=power_source,
        design=design,
        board=key,
        threads=int(threads),
        mel_bins=int(mel_bins),
        L_s=L,
        S_s=S,
        t_inference_s=t,
        active_s=float(result.active_s),
        listen_duty=float(result.duty),
        power_provenance=[line for line in provenance if line.startswith((key + ".", "all:"))],
    )
