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
``measurement_failure_reason``). Reason tokens follow HIL_write.md:
``latency_limit``, ``energy_limit``, ``missing_frontend_latency``,
``missing_energy``., with ``""`` for unknown values, plus a
``details`` entry for the worker's own log (not a CSV column).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional

from crest import worker_energy as we

# Reason tokens from HIL_write.md (Ping-Hung's worker spec, crest_integration 22e7eaa).
LATENCY_LIMIT = "latency_limit"
# Decimals of the latency columns written to report.csv (1 us).
LATENCY_DECIMALS = 3
ENERGY_LIMIT = "energy_limit"
MISSING_FRONTEND_LATENCY = "missing_frontend_latency"
MISSING_ENERGY = "missing_energy"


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
    _, table = we._preprocessing(path, int(mel_bins))
    entry = table.get((key, int(threads)))
    if entry is None:
        raise we.MissingLogmelTiming(f"no measured log-mel timing for {key} threads={threads} with {mel_bins} mel "
                                     f"bins (preprocessing.yaml)")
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
    energy_limit_mj: Optional[float] = None,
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
        "inference_latency_ms": round(t * 1e3, LATENCY_DECIMALS),
        "latency_ms": "",
        "energy_mj": "",
        "energy_source": "",
        "measurement_failure_reason": "",
        "details": {},
    }
    try:
        logmel_s = logmel_window_s(board, L_s, mel_bins, threads, paths.get("preprocessing_path"))
    except (we.MissingLogmelTiming, we.UnknownBoard) as exc:
        fields["measurement_failure_reason"] = MISSING_FRONTEND_LATENCY
        fields["details"] = {"error": str(exc), "worker_reason": type(exc).__name__}
        return fields
    latency_ms = (logmel_s + t) * 1e3
    limit_ms = 1000.0 * float(S_s)
    # Written rounded (no float noise such as 289.30400000000003); latency_ms is the sum of
    # the two written parts, so the host's frontend + inference == latency check holds exactly.
    # The limit check and the energy use the unrounded values (kept in details).
    logmel_ms = round(logmel_s * 1e3, LATENCY_DECIMALS)
    fields.update(logmel_latency_ms=logmel_ms,
                  latency_ms=round(logmel_ms + fields["inference_latency_ms"], LATENCY_DECIMALS))
    fields["details"] = {"latency_limit_ms": limit_ms, "latency_ms_unrounded": latency_ms,
                         "inference_ms_unrounded": t * 1e3, "logmel_ms_unrounded": logmel_s * 1e3}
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
        # Latency is known but the energy is not: error / missing_energy, latency kept.
        fields["measurement_failure_reason"] = MISSING_ENERGY
        fields["details"].update(error=str(exc), worker_reason=type(exc).__name__)
        return fields
    fields.update(energy_mj=energy.energy_mj, energy_source=energy.energy_source)
    fields["details"].update(energy=energy.as_dict())
    if energy_limit_mj is not None and energy.energy_mj > float(energy_limit_mj):
        # Keep the violating energy (HIL_write.md: infeasible / energy_limit).
        fields.update(measurement_status="infeasible", measurement_failure_reason=ENERGY_LIMIT)
        fields["details"]["reason"] = f"energy {energy.energy_mj:.3f} mJ > {float(energy_limit_mj):g} mJ"
        return fields
    fields["measurement_status"] = "valid"
    return fields
