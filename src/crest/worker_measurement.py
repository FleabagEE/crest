# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Latency feasibility and energy fields for one NAS hardware-worker trial.

Implements the rule in the course repo's ``Hardware_Integration_Guide.md``
(``crest_integration``, section 4): ``latency_ms`` is the log-mel time for the
whole window plus the inference time, and the trial passes only if
``latency_ms <= 1000 * S_s``. The log-mel time per window comes from
``analysis_scripts/energy/preprocessing.yaml`` (``window_s[L]``, the batch
time of a whole window for the board, threads and mel count), and the energy
from :func:`crest.worker_energy.energy_per_window_mj` (streaming design,
``energy_source="estimated"`` for datasheet power).

The check runs before the energy call. A trial that fails it is reported as
``measurement_status="infeasible"`` with ``measurement_failure_reason=
"latency_limit"``, with the latency fields still filled. An
:class:`~crest.worker_energy.InfeasibleTiming` from the energy function (for
example ``S > L`` with no time left to sleep) is reported the same way. A
missing log-mel timing or power entry is an ``error``; it is never written as
zero.

The returned dict holds only the hardware-owned CSV columns this module
decides (``measurement_status``, ``logmel_latency_ms``,
``inference_latency_ms``, ``latency_ms``, ``energy_mj``, ``energy_source``,
``measurement_failure_reason``), with ``""`` for unknown values, plus a
``details`` entry for the worker's own log (not a CSV column).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional

from crest import worker_energy as we

LATENCY_LIMIT = "latency_limit"
MISSING_LOGMEL_TIMING = "missing_logmel_timing"
MISSING_POWER = "missing_power_model"


def logmel_window_s(board: str, L_s: float, mel_bins: int = 64, threads: int = 1,
                    preprocessing_path: Optional[Path] = None) -> float:
    """Measured log-mel time for a whole ``L_s`` window (batch), in seconds.

    Raises
    ------
    UnknownBoard
        Unknown board name.
    MissingLogmelTiming
        No measured timing for the board, threads, mel count or window length.
    """
    key = we.board_key(board)
    path = str(preprocessing_path or we.estimator().DEFAULT_PREPROCESSING)
    _, table, mels = we._preprocessing(path)
    entry = table.get((key, int(threads)))
    if entry is None:
        raise we.MissingLogmelTiming(f"no measured log-mel timing for {key} with threads={threads}")
    if mels.get((key, int(threads))) != int(mel_bins):
        raise we.MissingLogmelTiming(f"no measured log-mel timing for {key} threads={threads} with {mel_bins} mel "
                                     f"bins (measured: {mels.get((key, int(threads)))})")
    window = entry.window_s.get(float(L_s))
    if window is None:
        raise we.MissingLogmelTiming(f"no measured {float(L_s):g} s window log-mel timing for {key} threads={threads}")
    return float(window)


def latency_and_energy_fields(
    board: str,
    t_inference_s: float,
    L_s: float,
    S_s: float,
    mel_bins: int = 64,
    threads: int = 1,
    power_source: str = "datasheet",
    **paths: Any,
) -> Dict[str, Any]:
    """Hardware-owned latency/energy fields for one trial's measured inference time.

    Parameters
    ----------
    board : str
        ``RP2040``, ``ESP32-S3`` or ``Pi4``.
    t_inference_s : float
        Measured inference time (median ``invoke()``), seconds.
    L_s, S_s : float
        Window and stride (release period), seconds.
    mel_bins, threads, power_source
        As in :func:`crest.worker_energy.energy_per_window_mj`.
    **paths
        Optional ``preprocessing_path`` / ``power_path`` / ``measured_path``.

    Returns
    -------
    dict
        ``measurement_status`` (``valid``, ``infeasible`` or ``error``), the
        latency fields in ms, ``energy_mj`` / ``energy_source`` (``""`` when not
        available), ``measurement_failure_reason`` (``""`` when valid) and
        ``details``.
    """
    t = float(t_inference_s)
    if not (math.isfinite(t) and t >= 0):
        raise ValueError(f"t_inference_s must be a finite time >= 0, got {t_inference_s!r}")
    fields: Dict[str, Any] = {
        "measurement_status": "error",
        "logmel_latency_ms": "",
        "inference_latency_ms": t * 1e3,
        "latency_ms": "",
        "energy_mj": "",
        "energy_source": "",
        "measurement_failure_reason": "",
        "details": {},
    }
    try:
        logmel_s = logmel_window_s(board, L_s, mel_bins, threads, paths.get("preprocessing_path"))
    except (we.MissingLogmelTiming, we.UnknownBoard) as exc:
        fields["measurement_failure_reason"] = MISSING_LOGMEL_TIMING
        fields["details"] = {"error": str(exc)}
        return fields
    latency_ms = (logmel_s + t) * 1e3
    limit_ms = 1000.0 * float(S_s)
    fields.update(logmel_latency_ms=logmel_s * 1e3, latency_ms=latency_ms)
    fields["details"] = {"latency_limit_ms": limit_ms}
    if latency_ms > limit_ms:
        fields.update(measurement_status="infeasible", measurement_failure_reason=LATENCY_LIMIT)
        fields["details"]["reason"] = f"latency {latency_ms:.3f} ms > {limit_ms:g} ms"
        return fields
    try:
        energy = we.energy_per_window_mj(board, t, L_s, S_s, mel_bins=mel_bins, threads=threads,
                                         power_source=power_source, **paths)
    except we.InfeasibleTiming as exc:
        fields.update(measurement_status="infeasible", measurement_failure_reason=LATENCY_LIMIT)
        fields["details"]["reason"] = str(exc)
        return fields
    except (we.MissingLogmelTiming, we.UnknownBoard) as exc:
        # Latency passed but energy cannot be obtained: the guide asks for "error".
        fields["measurement_failure_reason"] = MISSING_LOGMEL_TIMING if isinstance(exc, we.MissingLogmelTiming) \
            else MISSING_POWER
        fields["details"]["error"] = str(exc)
        return fields
    fields.update(measurement_status="valid", energy_mj=energy.energy_mj, energy_source=energy.energy_source)
    fields["details"].update(energy=energy.as_dict())
    return fields
