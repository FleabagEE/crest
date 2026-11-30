# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Store ina228_reader.py summaries in board_power_measured.yaml.

Pass the reader's ``INA228_WINDOW ...`` lines (``--line``, repeatable, or
``--from-file`` with the reader's saved output). Each window becomes one
sample of ``--board`` / ``--state``, with the meter details and a timestamp.
The file's comment header is preserved.

Example (after copying the reader output from the Pi):
    python analysis_scripts/energy/record_power_measurement.py \\
        --board rp2040 --state inference_nina_reset --from-file rp2040_inference_nina_reset.txt
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MEASURED = SCRIPT_DIR / "board_power_measured.yaml"
KEEP_FIELDS = ("power_w_mean", "power_w_std", "volts_mean", "amps_mean", "amps_std", "amps_min", "amps_max",
               "n", "seconds", "rate_hz", "power_resolution_w", "current_lsb_a", "die_temp_c", "shunt_ohms",
               "adc_range", "window", "t_start", "label")


def parse_window_line(line: str) -> Dict[str, Any]:
    """Parse one ``INA228_WINDOW key=value ...`` line into numbers/strings."""
    if not line.startswith("INA228_WINDOW "):
        raise ValueError(f"not an INA228_WINDOW line: {line[:60]!r}")
    fields: Dict[str, Any] = {}
    for token in line.split()[1:]:
        key, _, value = token.partition("=")
        try:
            fields[key] = int(value) if value.lstrip("-").isdigit() else float(value)
        except ValueError:
            fields[key] = value
    return {k: fields[k] for k in KEEP_FIELDS if k in fields}


def split_header(text: str) -> tuple:
    """Return ``(comment_header, yaml_body)``; the header is everything before the first key."""
    lines = text.splitlines(keepends=True)
    header: List[str] = []
    for line in lines:
        if line.strip() and not line.lstrip().startswith("#"):
            break
        header.append(line)
    return "".join(header), "".join(lines[len(header):])


def record(path: Path, board: str, state: str, windows: List[Dict[str, Any]], note: str = "") -> Dict[str, Any]:
    """Append windows to ``boards.<board>.states.<state>``; return the updated document."""
    header, body = split_header(path.read_text(encoding="utf-8"))
    data = yaml.safe_load(body)
    states = data["boards"][board]["states"]
    if state not in states:
        raise KeyError(f"unknown state {state!r} for {board}; expected one of {sorted(states)}")
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for window in windows:
        states[state] = (states[state] or []) + [dict(window, recorded_utc=stamp, note=note)]
    path.write_text(header + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return data


# Raw state behind each block, per board (P_active is per thread count on the Pi, like board_power.yaml).
BLOCK_STATES = {
    "esp32s3": {"P_active": "inference", "P_listen": "listen", "P_sleep": "sleep"},
    "rp2040": {"P_active": "inference_nina_{nina}", "P_listen": "listen_nina_{nina}"},
    "rpi4": {"P_active.threads_1": "active_1t", "P_active.threads_4": "active_4t", "P_listen": "idle"},
}


def block_from_windows(windows: List[Dict[str, Any]], state: str, offset_w: float, note: str) -> Dict[str, Any]:
    """A board_power.yaml-style value block from raw windows (offset-corrected)."""
    means = [float(w["power_w_mean"]) - offset_w for w in windows]
    resolution = max(float(w.get("power_resolution_w", 0.0)) for w in windows)
    n_total = sum(int(w["n"]) for w in windows)
    grand = sum(m * int(w["n"]) for m, w in zip(means, windows)) / n_total
    # Pooled std over all samples: within-window variance plus the spread of the window means.
    pooled = (sum(int(w["n"]) * (float(w["power_w_std"]) ** 2 + (m - grand) ** 2)
                  for m, w in zip(means, windows)) / n_total) ** 0.5
    return {
        "watts": [round(max(0.0, min(means) - resolution), 6), round(max(means) + resolution, 6)],
        "measured": True,
        "state": state,
        "mean_w": round(grand, 6),
        "std_w": round(pooled, 6),
        "rate_hz": round(sum(float(w["rate_hz"]) for w in windows) / len(windows), 2),
        "duration_s": round(sum(float(w["seconds"]) for w in windows), 1),
        "samples": n_total,
        "windows": len(windows),
        "offset_w_subtracted": offset_w,
        "source": note,
    }


def summarize(path: Path, offset_w: float = 0.0, datasheet_notes: Dict[str, Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write P_active / P_listen / P_sleep blocks (board_power.yaml structure) next to the raw states.

    ``offset_w`` is the no-load reading (subtracted from every window mean).
    ``datasheet_notes`` adds ``measured: false`` blocks that name the datasheet value
    used instead (e.g. the Pi, which this harness cannot power).
    """
    header, body = split_header(Path(path).read_text(encoding="utf-8"))
    data = yaml.safe_load(body)
    for board, entry in data.get("boards", {}).items():
        states = entry.get("states", {}) or {}
        nina = entry.get("nina_for_selection", "reset")
        for key, state_tpl in BLOCK_STATES.get(board, {}).items():
            state = state_tpl.format(nina=nina)
            windows = states.get(state) or []
            target, _, threads = key.partition(".")
            if not windows:
                continue
            block = block_from_windows(windows, state, offset_w,
                                       f"INA228 on the USB VBUS supply, {len(windows)} windows of state {state}")
            if threads:
                entry.setdefault(target, {})[threads] = block
            else:
                entry[target] = block
        for target, block in (datasheet_notes or {}).get(board, {}).items():
            name, _, threads = target.partition(".")
            if threads:
                entry.setdefault(name, {}).setdefault(threads, block)
            else:
                entry.setdefault(name, block)
    Path(path).write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return data


def main() -> int:
    """Record the given windows."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--board", choices=("rp2040", "esp32s3", "rpi4"))
    parser.add_argument("--state")
    parser.add_argument("--line", action="append", default=[], help="An INA228_WINDOW line (repeatable).")
    parser.add_argument("--from-file", type=Path, default=None, help="Reader output; INA228_WINDOW lines are used.")
    parser.add_argument("--note", default="", help="Free text, e.g. meter/breakout notes or ambient temperature.")
    parser.add_argument("--measured", type=Path, default=DEFAULT_MEASURED)
    parser.add_argument("--summarize", action="store_true",
                        help="Write P_active / P_listen / P_sleep blocks from the raw windows and exit.")
    parser.add_argument("--offset-w", type=float, default=0.0, help="No-load reading to subtract (W).")
    args = parser.parse_args()
    if args.summarize:
        power = yaml.safe_load((SCRIPT_DIR / "board_power.yaml").read_text(encoding="utf-8"))["boards"]["rpi4"]
        pi_note = ("NOT measured on the INA228 harness: a laptop USB-A port cannot supply a Pi 4 reliably "
                   "(decided 2026-11-29). Published figure from board_power.yaml used instead: ")
        datasheet = {"rpi4": {
            "P_listen": {"watts": power["P_listen"]["watts"], "measured": False,
                         "source": pi_note + "idle 2.7 W (Pi Dramble) - 2.89 W (Raspberry Pi thermal testing)."},
            "P_active.threads_1": {"watts": power["P_active"]["threads_1"]["watts"], "measured": False,
                                   "source": pi_note + "1-thread range derived from published idle / 4-core figures."},
        }}
        summarize(args.measured, args.offset_w, datasheet)
        print(f"wrote P_active / P_listen / P_sleep blocks to {args.measured} (offset {args.offset_w} W subtracted)")
        return 0
    if not args.board or not args.state:
        parser.error("--board and --state are required unless --summarize")
    lines = list(args.line)
    if args.from_file:
        lines += [l for l in args.from_file.read_text(encoding="utf-8").splitlines() if l.startswith("INA228_WINDOW ")]
    if not lines:
        parser.error("no INA228_WINDOW lines given")
    windows = [parse_window_line(l.strip()) for l in lines]
    record(args.measured, args.board, args.state, windows, args.note)
    watts = ", ".join(f"{w['power_w_mean'] * 1e3:.2f} mW" for w in windows)
    print(f"recorded {len(windows)} window(s) for {args.board}/{args.state}: {watts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
