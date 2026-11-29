# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""E1: does the NAS dummy (random-weight) model stand in for the trained one on hardware?

For each pilot trial that has both ``trial_NNN_dummy.tflite`` and
``trial_NNN_trained.tflite``, measure both on every requested board with the
hardware worker's own backends (``crest.hil_backends``: the same staging,
arena search, ESP32 PSRAM fallback, Pi SSH retries, 10 timed runs after 3
warm-up runs, median). Results go only to ``--out`` (default: this directory's
``results/``). Nothing is written to any ``report.csv``, and the pilot folder
is only read.

Per (trial, board, variant) it records: status, operators, inference median and
per-run samples, the tensor arena actually used and the arena size, static RAM,
the memory used (ESP32-S3), the deployed-RAM fit, and the bench files. The
summary table compares dummy and trained: inference difference and
arena / static-RAM difference in %.

    python analysis_scripts/e1_random_vs_trained/run_e1.py \\
        --pilot analysis_scripts/hil_worker/results/inputs/pilot_joint_4 \\
        --boards ESP32-S3 Pi4 --pi-host <pi-host> --pi-user <user>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from crest import hil_backends as hb  # noqa: E402
from crest.hil_worker import DEFAULT_RUNS, DEFAULT_WARMUP  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parent / "results"
VARIANTS = ("dummy", "trained")


def trials_with_both(pilot: Path) -> List[int]:
    """Trial numbers that have a dummy and a trained model."""
    found = []
    for dummy in sorted(pilot.glob("trial_*_dummy.tflite")):
        n = int(dummy.name.split("_")[1])
        if (pilot / f"trial_{n:03}_trained.tflite").exists():
            found.append(n)
    return found


def measure_one(backend: hb.Backend, platform: str, n: int, variant: str, pilot: Path, out: Path,
                runs: int, warmup: int) -> Dict[str, Any]:
    """One model on one board through the worker's backend."""
    model = pilot / f"trial_{n:03}_{variant}.tflite"
    request = json.loads((pilot / f"trial_{n:03}_config.json").read_text(encoding="utf-8"))
    workdir = out / platform / f"trial_{n:03}_{variant}"
    workdir.mkdir(parents=True, exist_ok=True)
    trial = hb.Trial(platform, n, f"e1-{variant}", model, request, workdir)
    started = time.monotonic()
    result = backend.measure(trial, runs, warmup)
    details = result.details or {}
    return {
        "trial": n, "board": platform, "variant": variant, "model": model.name,
        "status": result.status, "reason": result.reason, "ram_pass": result.ram_pass,
        "ops": sorted(hb.model_ops(model)),
        "inference_ms": None if result.inference_s is None else result.inference_s * 1e3,
        "samples_us": result.samples_us,
        "arena_used_bytes": details.get("arena_used_bytes"), "arena_kb": details.get("arena_kb"),
        "static_ram_bytes": details.get("static_ram_bytes"), "memory_location": details.get("memory_location"),
        "peak_ram_bytes": result.peak_ram_bytes, "flash_bytes": result.flash_bytes,
        "deployed_ram": details.get("deployed_ram"), "wall_s": round(time.monotonic() - started, 1),
        "details": details,
    }


def pct(a, b):
    """(b - a) / a in %, or None."""
    return None if a in (None, 0) or b is None else (b - a) / a * 100.0


def table(records: List[Dict[str, Any]]) -> str:
    """Markdown comparison table, one row per (trial, board)."""
    by = {(r["trial"], r["board"], r["variant"]): r for r in records}
    lines = ["| Trial | Board | Ops | Inference dummy ms | trained ms | diff % | RAM metric | dummy | trained | diff % |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for (n, board) in sorted({(r["trial"], r["board"]) for r in records}):
        d, t = by.get((n, board, "dummy")), by.get((n, board, "trained"))
        if not d or not t:
            continue
        if board == "Pi4":
            metric, dv, tv = "peak RSS growth B", d["peak_ram_bytes"], t["peak_ram_bytes"]
        else:
            metric, dv, tv = "arena used B", d["arena_used_bytes"], t["arena_used_bytes"]
        def f(v, fmt="{:,.3f}"):
            return "-" if v is None else fmt.format(v)
        status = "" if d["status"] == t["status"] == "ok" else f" ({d['status']}/{t['status']}: {d['reason']}/{t['reason']})"
        lines.append(f"| {n:03} | {board}{status} | {', '.join(d['ops'])} | {f(d['inference_ms'])} | {f(t['inference_ms'])} | "
                     f"{f(pct(d['inference_ms'], t['inference_ms']), '{:+.2f}')} | {metric} | {f(dv, '{:,}')} | "
                     f"{f(tv, '{:,}')} | {f(pct(dv, tv), '{:+.2f}')} |")
        if board != "Pi4":
            ds, ts = d["static_ram_bytes"], t["static_ram_bytes"]
            lines.append(f"| | | | | | | static RAM B ({d['memory_location']}/{t['memory_location']}) | {f(ds, '{:,}')} | "
                         f"{f(ts, '{:,}')} | {f(pct(ds, ts), '{:+.2f}')} |")
    return "\n".join(lines)


def main() -> int:
    """Measure every pair on every board, then write the JSON and the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pilot", type=Path, required=True, help="Pilot run folder (read only).")
    parser.add_argument("--boards", nargs="+", choices=("RP2040", "ESP32-S3", "Pi4"), required=True)
    parser.add_argument("--trials", type=int, nargs="*", default=None, help="Default: every trial with both models.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pi-host", default=None)
    parser.add_argument("--pi-user", default=None)
    parser.add_argument("--pi-python", default="crest-litert/bin/python")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    args = parser.parse_args()
    trials = args.trials or trials_with_both(args.pilot)
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    records: List[Dict[str, Any]] = []
    for board in args.boards:
        if board == "Pi4":
            if not args.pi_host:
                raise SystemExit("--pi-host is needed for Pi4")
            backend: hb.Backend = hb.Pi4Backend(args.pi_host, user=args.pi_user, python=args.pi_python)
        else:
            backend = hb.McuBackend(board)
        for n in trials:
            for variant in VARIANTS:
                record = measure_one(backend, board, n, variant, args.pilot, args.out, args.runs, args.warmup)
                records.append(record)
                print(json.dumps({k: record[k] for k in ("trial", "board", "variant", "status", "reason",
                                                         "inference_ms", "arena_used_bytes", "static_ram_bytes",
                                                         "peak_ram_bytes", "memory_location", "wall_s")}), flush=True)
    (args.out / f"e1_{'_'.join(b.replace('-', '') for b in args.boards)}_{stamp}.json").write_text(
        json.dumps({"pilot": str(args.pilot), "runs": args.runs, "warmup": args.warmup, "records": records},
                   indent=1, default=str) + "\n", encoding="utf-8")
    md = table(records)
    (args.out / f"e1_{'_'.join(b.replace('-', '') for b in args.boards)}_{stamp}.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
