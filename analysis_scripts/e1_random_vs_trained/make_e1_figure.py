# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""E1 figure: random-weight (dummy) vs trained models, latency and RAM per board.

Reads the committed E1 results straight from git (no checkout, no re-measurement):
- latency: median of the 10 timed runs per (board, trial, variant) in
  results/e1_per_run_samples.csv;
- RAM: the worker's peak_ram_bytes from the result JSONs (MCU: static RAM incl.
  the used tensor arena, PSRAM arena added once; Pi 4: LiteRT runner peak RSS growth).

    python make_e1_figure.py [--repo PATH] [--commit REV] [--out e1_random_vs_trained.png]

The data comes from commit 1d4c8ac (E1 results incl. the RP2040, 2026-12-03), via git show.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = "analysis_scripts/e1_random_vs_trained/results"
BOARDS = ("ESP32-S3", "Pi4", "RP2040")
LABEL = {"ESP32-S3": "ESP32-S3", "Pi4": "Raspberry Pi 4", "RP2040": "RP2040"}
COLOR = {"ESP32-S3": "#f47230", "Pi4": "#00b894", "RP2040": "#257de0"}  # validated categorical slots
MARKER = {"ESP32-S3": "o", "Pi4": "^", "RP2040": "s"}
SIZE = {"ESP32-S3": 60, "Pi4": 80, "RP2040": 150}  # hollow, nested sizes: overlapping points stay visible
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def git_show(repo, commit, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{commit}:{path}"], text=True)


def load(repo, commit):
    samples = {}
    for r in csv.DictReader(io.StringIO(git_show(repo, commit, f"{RESULTS}/e1_per_run_samples.csv"))):
        samples.setdefault((r["board"], int(r["trial"]), r["variant"]), []).append(int(r["invoke_us"]))
    latency = {k: statistics.median(v) / 1e3 for k, v in samples.items()}
    names = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "--name-only", commit, f"{RESULTS}/"],
                                    text=True).split()
    ram, status = {}, {}
    # Later result files win (the 14:03 ESP32-S3 file re-measured trial 004): sort by the
    # YYYYMMDD_HHMMSS stamp at the end of the name, not alphabetically.
    for name in sorted((n for n in names if n.endswith(".json")), key=lambda n: Path(n).stem[-15:]):
        for rec in json.loads(git_show(repo, commit, name))["records"]:
            key = (rec["board"], int(rec["trial"]), rec["variant"])
            status[key] = rec["status"]
            if rec.get("peak_ram_bytes") is not None:
                ram[key] = rec["peak_ram_bytes"]
    return latency, ram, status


def pairs(values):
    out = {}
    for (board, trial, variant), v in values.items():
        if variant == "dummy" and (board, trial, "trained") in values:
            out[(board, trial)] = (v, values[(board, trial, "trained")])
    return out


def max_rel(p, boards):
    return max(abs(t - d) / d * 100 for (b, _), (d, t) in p.items() if b in boards)


def panel(ax, p, title, unit, scale=1.0):
    lo = min(min(d, t) for d, t in p.values()) / scale
    hi = max(max(d, t) for d, t in p.values()) / scale
    lim = (lo / 1.8, hi * 1.8)
    ax.plot(lim, lim, linestyle=(0, (4, 3)), color=MUTED, linewidth=1, zorder=1, label="y = x")
    for b in BOARDS:
        pts = [(d / scale, t / scale, n) for (bb, n), (d, t) in sorted(p.items()) if bb == b]
        if pts:
            ax.scatter([x for x, _, _ in pts], [y for _, y, _ in pts], s=SIZE[b], marker=MARKER[b],
                       facecolors="none", edgecolors=COLOR[b], linewidths=2, zorder=3,
                       label=f"{LABEL[b]} ({len(pts)})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(f"Random weights ({unit})", color=MUTED, fontsize=9)
    ax.set_ylabel(f"Trained weights ({unit})", color=MUTED, fontsize=9)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2],
                    help="CREST repository (default: the one this script is in)")
    ap.add_argument("--commit", default="1d4c8ac")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("e1_random_vs_trained.png"))
    args = ap.parse_args()

    latency, ram, status = load(args.repo, args.commit)
    lat_p, ram_p = pairs(latency), pairs(ram)
    excluded = sorted({(b, n) for (b, n, v), s in status.items() if s != "ok"})
    for k in excluded:
        lat_p.pop(k, None)
        ram_p.pop(k, None)

    print("board    trial  latency dummy -> trained (ms)   diff %   | peak RAM dummy -> trained (B)   diff %")
    for k in sorted(lat_p):
        (ld, lt), (rd, rt) = lat_p[k], ram_p[k]
        print(f"{k[0]:8s} {k[1]:03d}   {ld:10.3f} -> {lt:10.3f}   {(lt - ld) / ld * 100:+6.2f}   | "
              f"{rd:>11,} -> {rt:>11,}   {(rt - rd) / rd * 100:+6.3f}")
    print("excluded (status not ok for both weights):", [(b, f"{n:03d}", status[(b, n, 'dummy')], status[(b, n, 'trained')])
                                                       for b, n in excluded])
    t_ep, r_ep = max_rel(lat_p, ("ESP32-S3", "Pi4")), max_rel(ram_p, ("ESP32-S3", "Pi4"))
    t_rp, r_rp = max_rel(lat_p, ("RP2040",)), max_rel(ram_p, ("RP2040",))
    print(f"max |difference| ESP32-S3 + Pi 4: time {t_ep:.2f} %, RAM {r_ep:.2f} %")
    print(f"max |difference| RP2040:          time {t_rp:.2f} %, RAM {r_rp:.3f} %")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 5.2))
    panel(a, lat_p, "(a) Inference latency", "ms")
    panel(b, ram_p, "(b) Peak RAM", "KiB", scale=1024)
    a.legend(frameon=False, fontsize=8.5, loc="upper left")
    note = (f"Max |diff|: time {t_ep:.2f} %, RAM {r_ep:.2f} %\n(ESP32-S3, Pi 4); "
            f"RP2040 {t_rp:.2f} % / {r_rp:.3f} %")
    b.text(0.03, 0.97, note, transform=b.transAxes, ha="left", va="top", fontsize=8.5, color=TEXT,
           bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=GRID))
    fig.suptitle("E1: random-weight (dummy) vs trained models measure the same", x=0.01, ha="left",
                 fontsize=12, color=TEXT)
    excl = ", ".join(f"{bb} trial {n:03d}" for bb, n in excluded)
    fig.text(0.01, 0.01, f"Median of 10 timed runs after 3 warm-up per point; RAM = worker peak_ram_bytes "
             f"(MCU static RAM incl. used arena; Pi runner peak RSS growth). Not shown: {excl} "
             f"(ram_limit with both weights, same verdict). Points of the same board overlap where the "
             f"trials are close (e.g. ESP32-S3 001/002 RAM).", fontsize=7, color=MUTED, wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(args.out, dpi=150)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
