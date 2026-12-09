# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""E1 slide figure: (trained - random) / random x 100 % per trial, latency and RAM.

Same data as make_e1_figure.py (read from git, no checkout):
    python make_e1_difference.py [--repo PATH] [--commit REV] [--out e1_difference.png]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from make_e1_figure import BOARDS, COLOR, GRID, LABEL, MARKER, MUTED, TEXT, load, pairs  # noqa: E402

YLIM = 1.5
SIZE = 140


def diffs(p):
    return {k: (t - d) / d * 100 for k, (d, t) in p.items()}


def panel(ax, dif, title, xpos, groups):
    ax.axhline(0, color=TEXT, linewidth=1.2, zorder=1)
    for y in (-1, 1):
        ax.axhline(y, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), alpha=0.6, zorder=1)
    for b in BOARDS:
        ks = [k for k in sorted(dif) if k[0] == b]
        ax.scatter([xpos[k] for k in ks], [dif[k] for k in ks], s=SIZE, marker=MARKER[b], facecolors="none",
                   edgecolors=COLOR[b], linewidths=2.5, zorder=3, label=LABEL[b])
    kmax = max(dif, key=lambda k: abs(dif[k]))
    v = dif[kmax]
    # directly below a negative point (above a positive one), clear of the neighbouring markers
    ax.annotate(f"{v:+.2f} %", (xpos[kmax], v), textcoords="offset points", xytext=(0, -16 if v < 0 else 16),
                ha="center", va="top" if v < 0 else "bottom", fontsize=15, color=TEXT, fontweight="bold")
    ax.set_ylim(-YLIM, YLIM)
    ax.set_yticks([-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
    ax.set_yticklabels([f"{t:+.1f}" if t else "0" for t in (-1.5, -1, -0.5, 0, 0.5, 1, 1.5)])
    ax.set_xticks([xpos[k] for k in sorted(xpos, key=xpos.get)], [f"{k[1]:03d}" for k in sorted(xpos, key=xpos.get)],
                  fontsize=12)
    ax.set_xlim(-0.6, max(xpos.values()) + 0.6)
    for b, (lo, hi) in groups.items():  # board group labels under the trial numbers
        ax.text((lo + hi) / 2, -0.075, LABEL[b], transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=13, color=COLOR[b], fontweight="bold")
    for b, (lo, hi) in list(groups.items())[1:]:
        ax.axvline(lo - 0.75, color=GRID, linewidth=1.2, zorder=0)
    ax.set_title(title, loc="left", fontsize=17, color=TEXT, pad=12)
    ax.set_ylabel("(trained − random) / random  [%]", fontsize=13, color=MUTED)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=12)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2],
                    help="CREST repository (default: the one this script is in)")
    ap.add_argument("--commit", default="1d4c8ac")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("e1_difference.png"))
    args = ap.parse_args()

    latency, ram, status = load(args.repo, args.commit)
    lat_p, ram_p = pairs(latency), pairs(ram)
    for k in [(b, n) for (b, n, v), s in status.items() if s != "ok"]:
        lat_p.pop(k, None)
        ram_p.pop(k, None)
    dl, dr = diffs(lat_p), diffs(ram_p)

    # x positions: trials grouped by board with a gap between groups
    xpos, groups, x = {}, {}, 0.0
    for b in BOARDS:
        ks = sorted(k for k in dl if k[0] == b)
        groups[b] = (x, x + len(ks) - 1)
        for k in ks:
            xpos[k] = x
            x += 1
        x += 0.5

    print("| Board | Trial | Latency random (ms) | trained (ms) | Δ latency % | RAM random (B) | trained (B) | Δ RAM % |")
    print("|---|---|---|---|---|---|---|---|")
    for k in sorted(xpos, key=xpos.get):
        (ld, lt), (rd, rt) = lat_p[k], ram_p[k]
        print(f"| {LABEL[k[0]]} | {k[1]:03d} | {ld:.3f} | {lt:.3f} | {dl[k]:+.3f} | {rd:,} | {rt:,} | {dr[k]:+.4f} |")
    assert all(abs(v) < YLIM for v in list(dl.values()) + list(dr.values())), "a value falls outside ±1.5 %"

    plt.rcParams["font.size"] = 12
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 9), facecolor="white")  # 16:9
    panel(a, dl, "(a) Inference latency difference", xpos, groups)
    panel(b, dr, "(b) Peak RAM difference", xpos, groups)
    fig.suptitle("E1: trained vs random weights, per trial", x=0.01, ha="left", fontsize=20, color=TEXT)
    fig.text(0.01, 0.015, "Median of 10 timed runs after 3 warm-up per trial; RAM = worker peak_ram_bytes. "
             "Dashed lines: ±1 %. RP2040 trial 004 not shown (ram_limit with both weights, same verdict).",
             fontsize=11, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.subplots_adjust(bottom=0.15, top=0.84)
    fig.savefig(args.out, dpi=300, facecolor="white")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
