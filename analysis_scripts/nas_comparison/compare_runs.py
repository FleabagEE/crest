# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Compare the HIL NAS runs (Dec 2026) on a common energy basis.

Runs (backups in ~/hil3_results/, byte-identical to the Drive run folders; read-only):
- baseline1      joint, MOTPE (TPE), L = 1 s, S = 1 s, skip_training on, seed 42
- baseline2      joint, MOTPE, seed 43: a replicate of baseline1 (measurement timeout 300 s)
- separate       separate studies per board (trials 1-100 from separate_final;
                 the Pi segment from separate_Pi, as decided)
- random         joint, Random sampler
- NoSkip         joint, MOTPE, skip_training off
- half_L         joint, MOTPE, L = 0.5 s, S = 1 s
- NSGA2          joint, NSGA-II (population 30), seed 42 (timeout 300 s). Read from NSGA2/rollback/:
                 the 150-trial report and history (the top-level copies were cut back to 82 trials
                 after the run finished).

Energy is recomputed for every valid row from its measured inference time with the
CURRENT worker energy model (crest.worker_energy) under two common bases:
- basis A: datasheet power for every board (power_source="datasheet");
- basis B: measured ESP32-S3 active / listen (INA228) + datasheet sleep, RP2040 and
  Pi datasheet (power_source="measured").
The energy written by each run is kept in trials.csv but never used for comparisons.

Outputs (this directory): trials.csv, summary_tables.md, q*_*.png.
summary.md is the hand-written narrative.
"""

from __future__ import annotations

import csv
import json
import os
import re
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BACKUP = Path.home() / "hil3_results"
# The CREST run root on Drive, for the stray-file check only (optional; e.g. the mounted shared folder).
DRIVE = Path(os.environ["CREST_RUN_ROOT"]) if os.environ.get("CREST_RUN_ROOT") else None
JOURNALS = REPO / "analysis_scripts" / "hil_worker" / "results"
PROTOCOL = JOURNALS / "crest_integration_6cba574" / "nas" / "protocol.py"
sys.path.insert(0, str(REPO / "src"))
from crest import nas_protocol  # noqa: E402
from crest import worker_energy as we  # noqa: E402

RUNS = {  # run -> (backup dir, journal dir, Drive dir)
    "baseline1": ("baseline1", "baseline1", "baseline1"),
    "separate": ("separate_final", "separate", "separate"),
    "separate_Pi": ("separate_Pi", "separate_Pi", "separate_Pi"),
    "random": ("random", "random", "random"),
    "NoSkip": ("NoSkip", "NoSkip", "NoSkip"),
    "half_L": ("half_L", "half_L", "half_L"),
    "baseline2": ("baseline2", "baseline2", "baseline2"),
    "NSGA2": ("NSGA2/rollback", "NSGA2", "NSGA2"),
}
# "joint" stays baseline1 (seed 42), the reference every Q compares against; baseline2 is its seed-43 replicate.
DESIGNS = ("joint", "separate", "random", "noskip", "half_L", "joint_seed43", "nsga2")
DESIGN_OF = {"baseline1": "joint", "random": "random", "NoSkip": "noskip", "half_L": "half_L",
             "baseline2": "joint_seed43", "NSGA2": "nsga2"}
BOARDS = ("RP2040", "ESP32-S3", "Pi4")
TIE_F1 = 0.02
REF = (0.0, 7500.0)  # hypervolume reference: F1 0, 7,500 mJ (the runs' resolved energy reference)
BASES = {"A": "datasheet", "B": "measured"}
BASIS_TEXT = {"A": "Basis A: datasheet power, all boards",
              "B": "Basis B: measured ESP32-S3 active/listen + datasheet sleep; RP2040, Pi datasheet"}
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # validated categorical slots 1-3
BOARD_COLORS = {"RP2040": BLUE, "ESP32-S3": ORANGE, "Pi4": AQUA}
MARKERS = {"RP2040": "s", "ESP32-S3": "o", "Pi4": "^"}
NOISE = {}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def fnum(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def journal(run):
    path = JOURNALS / RUNS[run][1] / "worker_journal.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def fail_cause(row, events):
    """Classify a FAIL from the worker journal (and the host's timeout)."""
    reason = row["measurement_failure_reason"]
    mine = [e for e in events if e.get("trial") == row["trial_num"] and e.get("attempt") == row["attempt_id"]]
    done = [e for e in mine if e["event"] == "measure_done"]
    board = done[-1].get("details", {}).get("board", {}) if done else {}
    if reason == "timeout":
        if any(e.get("outcome") == "written" for e in done):
            return "Drive sync: worker wrote a result, host never saw it (host timeout)"
        if any(str(e.get("outcome", "")).startswith("discarded") for e in done):
            return "Drive sync: worker saw the row late; host timed out mid-measurement"
        return "Drive sync: worker never saw the row as pending (host timeout)"
    if reason == "device_timeout" and board.get("bench_reason") == "bench_timeout":
        return "USB: upload hung, bench killed at 90 s (stuck esptool)"
    if reason == "connection_error" and "serial port" in str(board.get("error", "")):
        return "USB: board off the bus (usbip re-attach)"
    if reason == "connection_error" and "No route to host" in json.dumps(board):
        return "Network: Pi unreachable"
    if board.get("worker_reason") == "governor":
        return "Pi governor not 'performance' (worker refused)"
    return f"other: {reason}"


def energy(row, basis):
    """Energy (mJ, midpoint) for a valid row under a common basis, from its inference time."""
    t = fnum(row["inference_latency_ms"])
    if row["valid_candidate"] != "1" or t is None:
        return None, "", None
    e = we.energy_per_window_mj(row["platform"], t / 1e3, float(row["L_s"]), float(row["S_s"]),
                                mel_bins=int(row["mel_bins"]), power_source=BASES[basis])
    return e.energy_mj, e.energy_source, e.active_s


def esp32_light_sleep_w():
    """Mean of the INA228 light-sleep windows (USB-powered, USB-JTAG alive: an upper bound for P_sleep)."""
    data = yaml.safe_load((REPO / "analysis_scripts" / "energy" / "board_power_measured.yaml").read_text())
    w = [s["power_w_mean"] for s in data["boards"]["esp32s3"]["states"]["sleep"]]
    return statistics.mean(w), len(w)


def datasheet_sleep_w(board="esp32s3"):
    data = yaml.safe_load((REPO / "analysis_scripts" / "energy" / "board_power.yaml").read_text())
    return statistics.mean(data["boards"][board]["P_sleep"]["watts"])


P_SLEEP_USB, _ = esp32_light_sleep_w()
P_SLEEP_DS = datasheet_sleep_w()


def load(p):
    rows = []
    for run, (backup, *_rest) in RUNS.items():
        cfg = yaml.safe_load((BACKUP / backup / "config.txt").read_text())["settings"]
        events = journal(run)
        for r in csv.DictReader(open(BACKUP / backup / "report.csv", newline="")):
            n = int(r["trial_num"])
            if run == "separate":
                design = "separate" if n <= 100 else "excluded"
                segment = r["platform"] if n <= 100 else "Pi4 (original, network down)"
                index = n if n <= 100 else None
            elif run == "separate_Pi":
                design, segment, index = "separate", "Pi4 (re-run)", 100 + n
            else:
                design, segment, index = DESIGN_OF[run], ("joint" if run == "baseline1" else run), n
            kind, _ = p.measurement_outcome(r, cfg)
            state = "FAIL" if r["objective_f1"] == "" else "COMPLETE"
            out = {"run": run, "design": design, "segment": segment, "eval_index": index, **{k: r[k] for k in (
                "trial_num", "attempt_id", "architecture_id", "platform", "mel_bins", "L_s", "S_s", "MACs", "params",
                "estimated_ram_bytes", "measurement_status", "measurement_failure_reason", "RAM_pass",
                "logmel_latency_ms", "inference_latency_ms", "latency_ms", "energy_mj", "energy_source", "macro_f1",
                "test_macro_f1", "objective_f1", "objective_energy_mj", "valid_candidate", "training_status", "skipped",
                "training_cache_hit", "epochs", "training_time_s", "measurement_time_s", "total_trial_time_s",
                "restart_count")}}
            out.update(v3_outcome=kind, optuna_state=state, fail_cause=fail_cause(r, events) if state == "FAIL" else "")
            out.update(energy_mj_written=out.pop("energy_mj"), energy_source_written=out.pop("energy_source"))
            for basis in BASES:
                e, src, *act = energy(r, basis)
                out[f"energy_mj_{basis}"] = "" if e is None else round(e, 6)
                out[f"energy_source_{basis}"] = src
            # Sensitivity: basis B with the ESP32-S3 sleeping at the USB-measured light-sleep power.
            e_b = out["energy_mj_B"]
            sleep_s = max(0.0, float(r["S_s"]) - float(r["L_s"]) - act[0]) if e_b != "" else 0.0
            out["energy_mj_B_usb_sleep"] = "" if e_b == "" else round(
                e_b + ((P_SLEEP_USB - P_SLEEP_DS) * sleep_s * 1e3 if r["platform"] == "ESP32-S3" else 0.0), 6)
            rows.append(out)
    return rows


def points(rows, basis):
    return [(float(r["objective_f1"]), float(r[f"energy_mj_{basis}"]), r) for r in rows
            if r["valid_candidate"] == "1" and r[f"energy_mj_{basis}"] != ""]


def pareto(pts):
    front = [a for a in pts if not any(b[0] >= a[0] and b[1] <= a[1] and (b[0] > a[0] or b[1] < a[1]) for b in pts)]
    return sorted(front, key=lambda x: x[1])


def hypervolume(pts, ref=REF):
    pts = sorted({(f, e) for f, e, *_ in pts if f > ref[0] and e < ref[1]}, key=lambda x: x[1])
    area, best = 0.0, ref[0]
    for i, (f, e) in enumerate(pts):
        best = max(best, f)
        nxt = pts[i + 1][1] if i + 1 < len(pts) else ref[1]
        area += (nxt - e) * (best - ref[0])
    return area


def anytime(rows, basis, order):
    curve, pts = [], []
    for r in sorted(rows, key=order):
        if r["valid_candidate"] == "1" and r[f"energy_mj_{basis}"] != "":
            pts.append((float(r["objective_f1"]), float(r[f"energy_mj_{basis}"])))
        curve.append(hypervolume(pts))
    return curve


def host_times(run):
    lines = (BACKUP / RUNS[run][0] / "nas.log").read_text(errors="replace").splitlines()
    stamp = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
    starts, fails, resumes, told, study = [], [], [], {}, []
    for l in lines:
        m = stamp.match(l)
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        if " Study host=" in l:
            starts.append(t)
            study.append((t, l))
        elif "Study failed" in l or "Study interrupted" in l:  # NSGA2: one manual interrupt + restart
            fails.append(t)
        elif "Resume=True" in l:
            resumes.append(t)
        m2 = re.search(r"\[Trial (\d+)/\d+\] Optuna=", l)
        if m2:
            told[int(m2.group(1))] = t

    def active_until(n):
        end = told[n]
        gap = sum((min([r for r in resumes if r > f], default=end) - f).total_seconds() for f in fails if f < end)
        return (end - starts[0]).total_seconds() - gap
    return {"start": starts[0], "end": max(told.values()), "failures": len(fails), "active_until": active_until,
            "told": told, "study": study}


def integrity(p, run):
    """The same checks as the earlier per-run integrity pass (host v3 rules)."""
    cfg_full = yaml.safe_load((BACKUP / RUNS[run][0] / "config.txt").read_text())
    rows = p.Report(BACKUP / RUNS[run][0], str(cfg_full["run_id"])).read()
    nums = [int(r["trial_num"]) for r in rows]
    bad = 0
    for r in rows:
        if r["latency_ms"] and abs(float(r["logmel_latency_ms"]) + float(r["inference_latency_ms"])
                                   - float(r["latency_ms"])) > 0.0011:
            bad += 1
        try:
            p.verify_outcome(r, cfg_full["settings"], cfg_full.get("objective_policy", p.LEGACY_POLICY))
        except Exception:  # noqa: BLE001 - counted, reported as a failure
            bad += 1
    drive = DRIVE / RUNS[run][2] if DRIVE else None
    stray = sorted(f.name for f in drive.iterdir()
                   if (f.name.startswith("report") and f.name != "report.csv") or f.name.startswith("tmp")) \
        if drive and drive.exists() else ["(not checked: set CREST_RUN_ROOT)"]
    dup = sum(n > 1 for n in Counter((r["trial_num"], r["attempt_id"]) for r in rows).values())
    restarts = [r["trial_num"] for r in rows if r["restart_count"] not in ("", "0")]
    return (f"| {run} | {len(rows)} | {nums == list(range(1, len(rows) + 1))} | {dup} | "
            f"{sum(r['trial_status'] == 'finalized' for r in rows)} | {sum(r['measurement_status'] == 'pending' for r in rows)} | "
            f"{', '.join(stray) or 'none'} | {', '.join(restarts) or 'none'} | {bad} | {cfg_full.get('objective_policy', '?')} |")


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=8)


def note(fig, text):
    fig.text(0.01, 0.01, text, fontsize=7, color=MUTED)


def fronts_plot(name, title, a_rows, b_rows, a_label, b_label, basis, extra=()):
    """Feasible points and Pareto fronts; `extra` adds (rows, color, label) series (e.g. a second seed)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for rows_, color, label in ((a_rows, BLUE, a_label), (b_rows, ORANGE, b_label), *extra):
        for b in BOARDS:
            pts = points([r for r in rows_ if r["platform"] == b], basis)
            if pts:
                ax.scatter([e for f, e, _ in pts], [f for f, e, _ in pts], s=20, marker=MARKERS[b], facecolors="none",
                           edgecolors=color, linewidths=1.0, alpha=0.5)
        fr = pareto(points(rows_, basis))
        ax.step([e for f, e, _ in fr], [f for f, e, _ in fr], where="post", color=color, linewidth=2,
                label=f"{label}: front {len(fr)}, HV {hypervolume(points(rows_, basis)):.0f}")
        ax.scatter([e for f, e, _ in fr], [f for f, e, _ in fr], s=40, color=color, edgecolors="white", linewidths=1.5,
                   zorder=3)
    ax.set_xscale("log")
    style(ax, title, "Energy per 1 s period (mJ, log scale)", "Validation macro F1")
    for b in BOARDS:
        ax.scatter([], [], marker=MARKERS[b], facecolors="none", edgecolors=MUTED, label=f"{b} (all feasible)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    note(fig, BASIS_TEXT[basis] + ". Recomputed from each row's inference time with the current worker model.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(HERE / name, dpi=110)
    plt.close(fig)


def hv_plot(name, title, curves, basis, ylim=None):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for curve, color, dash, label in curves:
        ax.plot(range(1, len(curve) + 1), curve, color=color, linewidth=2, linestyle=dash, label=label)
    if ylim:
        ax.set_ylim(*ylim)
    # end labels, one per distinct final value, nudged at least 11 px apart so they never overlap
    fig.canvas.draw()
    ends = sorted({round(c[-1]) for c, *_ in curves})
    placed = []
    for v in ends:
        y_px = ax.transData.transform((0, v))[1]
        y_px = max([y_px] + [q + 11 for q in placed[-1:]])
        placed.append(y_px)
        ax.annotate(f"{v:.0f}", (max(len(c) for c, *_ in curves), v), textcoords="offset points",
                    xytext=(4, (y_px - ax.transData.transform((0, v))[1]) * 72 / fig.dpi - 3), fontsize=8, color=TEXT)
    style(ax, title, "Hardware evaluations dispatched (incl. FAIL)",
          "Hypervolume (F1 × mJ)" + (f", axis from {ylim[0]:.0f}" if ylim else ""))
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    note(fig, BASIS_TEXT[basis] + f"; reference F1 = {REF[0]:.0f}, energy = {REF[1]:.0f} mJ.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(HERE / name, dpi=110)
    plt.close(fig)


def choice_plot(name, title, series):
    fig, axes = plt.subplots(1, len(series), figsize=(5 * len(series), 3.8), sharey=True)
    for ax, (label, rows_) in zip(axes, series):
        seq = sorted(rows_, key=lambda r: r["eval_index"])
        ends = {}
        for b in BOARDS:
            cum, c = [], 0
            for r in seq:
                c += r["platform"] == b
                cum.append(c)
            ax.plot(range(1, len(cum) + 1), cum, color=BOARD_COLORS[b], linewidth=2, label=b)
            ends[b] = cum[-1]
        # end labels, nudged apart so they never overlap (min gap 8 trials on a ~120 axis)
        placed = []
        for b in sorted(ends, key=ends.get):
            y = max([ends[b]] + [q + 8 for q in placed[-1:]])
            placed.append(y)
            ax.annotate(f"{b} {ends[b]}", (len(seq), y), textcoords="offset points", xytext=(4, -3), fontsize=8,
                        color=TEXT)
        ax.set_xlim(0, 190)
        style(ax, label, "Hardware evaluation", "Cumulative trials")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=110)
    plt.close(fig)


def bar_pair(name, title, cats, a_vals, b_vals, a_label, b_label, ylabel, fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.38
    for k, (vals, color, label) in enumerate(((a_vals, BLUE, a_label), (b_vals, ORANGE, b_label))):
        xs = [x + (k - 0.5) * w for x in range(len(cats))]
        ax.bar(xs, vals, width=w, color=color, edgecolor="white", linewidth=2, label=label)
        for x, v in zip(xs, vals):
            ax.annotate(fmt.format(v), (x, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7,
                        color=TEXT)
    ax.set_xticks(range(len(cats)), cats, fontsize=8)
    style(ax, title, "", ylabel)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=110)
    plt.close(fig)


def main():
    p = nas_protocol.load_protocol(PROTOCOL)
    rows = load(p)
    with open(HERE / "trials.csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    D = {d: [r for r in rows if r["design"] == d] for d in DESIGNS}
    T = {run: host_times(run) for run in RUNS}
    L = []
    a = L.append
    inf = lambda rs: sum(r["optuna_state"] == "COMPLETE" and r["valid_candidate"] != "1" for r in rs)  # noqa: E731

    # ---------- 0. integrity and settings ----------
    a("## 0. Integrity and settings\n")
    a("| Run | rows | contiguous 1..n | duplicate (trial, attempt) | finalized | pending | stray report/tmp on Drive | "
      "rows with restart_count > 0 | rows failing latency-sum / verify_outcome | objective policy |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for run in RUNS:
        a(integrity(p, run))
    keys = ("sampler", "population_size", "sampler_seed", "n_startup_trials", "hw_selection", "trials", "measurement_timeout_s",
            "skip_training", "epochs", "patience", "L_s", "S_s", "mel_bins", "platforms")
    a("\nconfig.txt settings (sections flattened):\n")
    a("| Run | " + " | ".join(keys) + " | host git_sha | feature fingerprints (64 / 128) |")
    a("|" + "---|" * (len(keys) + 3))
    for run in RUNS:
        c = yaml.safe_load((BACKUP / RUNS[run][0] / "config.txt").read_text())
        flat = {k: v for sec in c["settings"].values() if isinstance(sec, dict) for k, v in sec.items()}
        fp = c.get("cache_fingerprints") or {}
        a(f"| {run} | " + " | ".join(str(flat.get(k, "-")) for k in keys)
          + f" | {str((c.get('versions') or {}).get('git_sha', '-'))[:7]} | {str(fp.get(64, '-'))[:10]} / {str(fp.get(128, '-'))[:10]} |")
    a("\n`Study host=` lines in each run's nas.log (one per host start):\n")
    a("| Run | Time (UTC) | sampler | epochs | patience | L_s | S_s | skip_training | hw_selection | trials |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for run, t in T.items():
        for when, line in t["study"]:
            g = lambda k: (re.search(rf"\b{k}=(\S+)", line) or [None, "-"])[1]  # noqa: E731
            a(f"| {run} | {when:%m-%d %H:%M} | {g('sampler')} | {g('epochs')} | {g('patience')} | {g('L_s')} | "
              f"{g('S_s')} | {g('skip_training')} | {g('hw_selection')} | {g('trials')} |")

    # ---------- 1. accounting ----------
    a("\n## 1. Accounting per run and board (COMPLETE = told to Optuna with values; FAIL = told as failed)\n")
    a("| Design | Board | Evaluations | COMPLETE | feasible | infeasible | FAIL |")
    a("|---|---|---|---|---|---|---|")
    for d in DESIGNS:
        for b in BOARDS + ("all",):
            sub = [r for r in D[d] if b == "all" or r["platform"] == b]
            a(f"| {d} | {b} | {len(sub)} | {sum(r['optuna_state'] == 'COMPLETE' for r in sub)} | "
              f"{sum(r['valid_candidate'] == '1' for r in sub)} | {inf(sub)} | "
              f"{sum(r['optuna_state'] == 'FAIL' for r in sub)} |")
    a("\nFAIL causes:\n")
    a("| Design (run) | Board | Trial | Cause |")
    a("|---|---|---|---|")
    for r in rows:
        if r["optuna_state"] == "FAIL" and r["design"] != "excluded":
            a(f"| {r['design']} ({r['run']}) | {r['platform']} | {r['trial_num']} | {r['fail_cause']} |")
    excl = Counter(r["fail_cause"] for r in rows if r["design"] == "excluded" and r["optuna_state"] == "FAIL")
    a(f"\nExcluded (not in any design): separate's original Pi segment, trials 101-150: {dict(excl)}.\n")
    a("Infeasible COMPLETE evaluations by reason:\n")
    a("| Design | Board | ram_limit | latency_limit | other |")
    a("|---|---|---|---|---|")
    for d in DESIGNS:
        for b in BOARDS:
            c = Counter(r["measurement_failure_reason"] for r in D[d]
                        if r["platform"] == b and r["optuna_state"] == "COMPLETE" and r["valid_candidate"] != "1")
            a(f"| {d} | {b} | {c.get('ram_limit', 0)} | {c.get('latency_limit', 0)} | "
              f"{sum(v for k, v in c.items() if k not in ('ram_limit', 'latency_limit'))} |")

    # ---------- 2. energy on a common basis ----------
    a("\n## 2. Energy on a common basis\n")
    a(BASIS_TEXT["A"] + ". " + BASIS_TEXT["B"] + ". Written energies are in trials.csv (`energy_mj_written`) "
      "but are not compared.\n")
    a("| Design | Board | valid rows | median written (mJ) | median A (mJ) | median B (mJ) | energy_source under B |")
    a("|---|---|---|---|---|---|---|")
    for d in DESIGNS:
        for b in BOARDS:
            v = [r for r in D[d] if r["platform"] == b and r["valid_candidate"] == "1" and r["energy_mj_A"] != ""]
            if v:
                med = lambda k: statistics.median(float(r[k]) for r in v)  # noqa: E731
                a(f"| {d} | {b} | {len(v)} | {med('energy_mj_written'):.1f} | {med('energy_mj_A'):.1f} | "
                  f"{med('energy_mj_B'):.1f} | {dict(Counter(r['energy_source_B'] for r in v))} |")
    a("\nFronts and hypervolume (reference F1 0, 7,500 mJ):\n")
    a("| Basis | Design | Board | feasible | front (distinct archs) | HV | best F1 | lowest energy (mJ) |")
    a("|---|---|---|---|---|---|---|---|")
    for basis in BASES:
        for d in DESIGNS:
            for b in ("all",) + BOARDS:
                pts = points([r for r in D[d] if b == "all" or r["platform"] == b], basis)
                if not pts:
                    a(f"| {basis} | {d} | {b} | 0 | - | 0 | - | - |")
                    continue
                fr = pareto(pts)
                a(f"| {basis} | {d} | {b} | {len(pts)} | {len(fr)} ({len({r['architecture_id'] for *_, r in fr})}) | "
                  f"{hypervolume(pts):.0f} | {max(f for f, *_ in pts):.4f} | {min(e for _, e, _ in pts):.1f} |")
    a("\nFront points, basis B:\n")
    a("| Design | Trial | Board | mel | F1 (val) | test F1 | energy B (mJ) | energy A (mJ) |")
    a("|---|---|---|---|---|---|---|---|")
    for d in DESIGNS:
        for f, e, r in pareto(points(D[d], "B")):
            a(f"| {d} | {r['run']} {r['trial_num']} | {r['platform']} | {r['mel_bins']} | {f:.4f} | "
              f"{fnum(r['test_macro_f1'], float('nan')):.4f} | {e:.1f} | {float(r['energy_mj_A']):.1f} |")

    # ---------- Q1 ----------
    a("\n## Q1. Joint (baseline1 seed 42, baseline2 seed 43) vs separate (one seed, 42), same 150 evaluations\n")
    seg_pos = {id(r): (r["eval_index"] - 1) % 50 for r in D["separate"]}
    for basis in BASES:
        cj = anytime(D["joint"], basis, lambda r: r["eval_index"])
        cj2 = anytime(D["joint_seed43"], basis, lambda r: r["eval_index"])
        cs = anytime(D["separate"], basis, lambda r: r["eval_index"])
        ci = anytime(D["separate"], basis, lambda r: (seg_pos[id(r)], BOARDS.index(r["platform"])))
        a(f"Basis {basis}, HV after 10 / 30 / 50 / 100 / 150: joint seed 42 "
          + " / ".join(f"{cj[n - 1]:.0f}" for n in (10, 30, 50, 100, 150)) + "; joint seed 43 "
          + " / ".join(f"{cj2[n - 1]:.0f}" for n in (10, 30, 50, 100, 150)) + "; separate as run "
          + " / ".join(f"{cs[n - 1]:.0f}" for n in (10, 30, 50, 100, 150)) + "; separate interleaved "
          + " / ".join(f"{ci[n - 1]:.0f}" for n in (10, 30, 50, 100, 150)) + ".\n")
        if basis == "B":
            hv_plot("q1_hypervolume.png", "Q1 joint vs separate: hypervolume vs evaluations (basis B)",
                    [(cj, BLUE, "-", "joint seed 42 (baseline1)"), (cj2, AQUA, "-", "joint seed 43 (baseline2)"),
                     (cs, ORANGE, "-", "separate, as run (seed 42 only)"),
                     (ci, ORANGE, (0, (4, 3)), "separate, interleaved")], "B")
    best = lambda rs, b: max((float(r["objective_f1"]) for r in rs if r["platform"] == b  # noqa: E731
                              and r["valid_candidate"] == "1"), default=float("nan"))
    for b in ("ESP32-S3", "Pi4"):
        fs = best(D["separate"], b)
        for d, seed in (("joint", 42), ("joint_seed43", 43)):
            fj = best(D[d], b)
            a(f"- {b} best F1: joint seed {seed} {fj:.4f} vs separate {fs:.4f} (Δ {fj - fs:+.4f}"
              f"{', tie' if abs(fj - fs) < TIE_F1 else ''}).")
    a("\nBoard choice (evaluations RP2040 / ESP32-S3 / Pi4): " + "; ".join(
        f"{lab} {' / '.join(str(sum(r['platform'] == b for r in D[d])) for b in BOARDS)}"
        for d, lab in (("joint", "joint seed 42"), ("joint_seed43", "joint seed 43"), ("separate", "separate (seed 42)")))
      + ". Separate was run with one seed only.")
    fronts_plot("q1_fronts.png", "Q1 joint (two seeds) vs separate (one seed): feasible fronts (basis B)",
                D["joint"], D["separate"], "joint seed 42", "separate seed 42", "B",
                extra=[(D["joint_seed43"], AQUA, "joint seed 43")])
    choice_plot("q1_board_choice.png", "Q1 cumulative trials per board (separate: one seed only)",
                [("joint seed 42 (baseline1)", D["joint"]), ("joint seed 43 (baseline2)", D["joint_seed43"]),
                 ("separate seed 42 (fixed 50 / 50 / 50)", D["separate"])])

    # ---------- Q2 ----------
    a("\n## Q2. TPE (baseline1) vs Random (random)\n")
    for basis in BASES:
        cj = anytime(D["joint"], basis, lambda r: r["eval_index"])
        cr = anytime(D["random"], basis, lambda r: r["eval_index"])
        a(f"Basis {basis}, HV after 10 / 30 / 60 / 100 / 150: TPE "
          + " / ".join(f"{cj[n - 1]:.0f}" for n in (10, 30, 60, 100, 150)) + "; Random "
          + " / ".join(f"{cr[n - 1]:.0f}" for n in (10, 30, 60, 100, 150)) + ".\n")
        if basis == "B":
            hv_plot("q2_hypervolume.png", "Q2 TPE vs Random: hypervolume vs evaluations (basis B)",
                    [(cj, BLUE, "-", "TPE (baseline1)"), (cr, ORANGE, "-", "Random")], "B", ylim=(5000, 5560))
    fronts_plot("q2_fronts.png", "Q2 TPE vs Random: feasible fronts (basis B)", D["joint"], D["random"],
                "TPE (baseline1)", "Random", "B")
    a("| Sampler | Board | evals | evals 31-150 (after start-up) | infeasible | infeasible in 31-150 | FAIL | best F1 |")
    a("|---|---|---|---|---|---|---|---|")
    for d in ("joint", "random"):
        for b in BOARDS + ("all",):
            sub = [r for r in D[d] if b == "all" or r["platform"] == b]
            late = [r for r in sub if r["eval_index"] > 30]
            v = [float(r["objective_f1"]) for r in sub if r["valid_candidate"] == "1"]
            a(f"| {d} | {b} | {len(sub)} | {len(late)} | {inf(sub)} | {inf(late)} | "
              f"{sum(r['optuna_state'] == 'FAIL' for r in sub)} | {max(v) if v else float('nan'):.4f} |")
    hist = {run: json.load(open(BACKUP / RUNS[run][0] / "optuna_history.json"))["trials"]
            for run in ("baseline1", "NoSkip", "random")}  # NSGA2 history is loaded in Q5
    same_r = [hist["baseline1"][i]["params"] == hist["random"][i]["params"] for i in range(150)]
    a(f"\n- Identical proposals baseline1 vs random: {sum(same_r)} of 150 "
      f"(trials {[i + 1 for i, x in enumerate(same_r) if x][:5]}{'...' if sum(same_r) > 5 else ''}).")
    choice_plot("q2_board_choice.png", "Q2 cumulative trials per board",
                [("TPE (baseline1)", D["joint"]), ("Random", D["random"])])
    bar_pair("q2_infeasible.png", "Q2 infeasible evaluations per board (all 150)",
             list(BOARDS), [inf([r for r in D["joint"] if r["platform"] == b]) for b in BOARDS],
             [inf([r for r in D["random"] if r["platform"] == b]) for b in BOARDS], "TPE (baseline1)", "Random",
             "Evaluations", "{:.0f}")

    # ---------- Q3 ----------
    a("\n## Q3. skip_training: baseline1 (on) vs NoSkip (off)\n")
    same = [hist["baseline1"][i]["params"] == hist["NoSkip"][i]["params"] for i in range(150)]
    first_diff = next((i + 1 for i, x in enumerate(same) if not x), None)
    a(f"- Proposals: baseline1 and NoSkip agree on {sum(same)} of 150 trials; the first difference is at trial "
      f"{first_diff}.")
    a("- Why the proposals diverge: each host session builds its sampler with seed = sampler_seed + completed "
      "trials (nas/search.py:47-48, run.py:628-630), so any host restart starts a new stream. NoSkip restarted "
      "after trial 1 (Study lines 07:36 and 07:51), so the two runs are not paired beyond trial 1.")
    a("- Objective of an infeasible trial is F1 0 + penalty energy in both runs (skip_training changes only "
      "whether its training is stopped early, not what Optuna is told).")
    a("\nTraining noise, from architectures trained independently in two different L = 1 s runs (each run has "
      "its own training_cache; cache hits excluded):\n")
    l1 = [r for r in rows if r["L_s"] == "1.0" and r["macro_f1"] and r["training_cache_hit"] == "0"
          and r["training_status"] == "completed"]
    by_arch = {}
    for r in l1:
        by_arch.setdefault(r["architecture_id"], []).append(r)
    noise = [abs(float(x["macro_f1"]) - float(y["macro_f1"])) for rs_ in by_arch.values()
             for i, x in enumerate(rs_) for y in rs_[i + 1:] if x["run"] != y["run"]]
    a(f"- {len(noise)} cross-run pairs: |ΔF1| median {statistics.median(noise):.4f}, mean "
      f"{statistics.mean(noise):.4f}, 90th percentile {sorted(noise)[int(0.9 * len(noise))]:.4f}, max "
      f"{max(noise):.4f}; {sum(n >= TIE_F1 for n in noise)} of {len(noise)} are >= {TIE_F1}.")
    NOISE.update(n=len(noise), median=statistics.median(noise), max=max(noise),
                 over=sum(n >= TIE_F1 for n in noise))
    a("\nTraining cost in epochs (independent of Colab GPU speed; cache hits excluded):\n")
    a("| Run | trainings | epochs, all | epochs on non-valid trials (trials) | trainings stopped early | "
      "median s/epoch (GPU speed) |")
    a("|---|---|---|---|---|---|")
    for run in ("baseline1", "NoSkip", "random", "half_L", "baseline2", "NSGA2"):
        rs_ = [r for r in rows if r["run"] == run and r["training_cache_hit"] == "0"]
        ep = lambda f: sum(int(r["epochs"] or 0) for r in rs_ if f(r))  # noqa: E731
        spe = [float(r["training_time_s"]) / float(r["epochs"]) for r in rs_
               if r["training_status"] == "completed" and r["epochs"] not in ("", "0") and r["training_time_s"]]
        a(f"| {run} | {len(rs_)} | {ep(lambda r: True)} | {ep(lambda r: r['valid_candidate'] != '1')} "
          f"({sum(r['valid_candidate'] != '1' for r in rs_)}) | {sum(r['training_status'] == 'canceled' for r in rs_)} | "
          f"{statistics.median(spe):.1f} |")
    q3 = {}
    a("\n| Run | active host time (h) | training, all trials (h) | training on non-valid trials (h) | "
      "trainings cut short | measurement (h) | host failures |")
    a("|---|---|---|---|---|---|---|")
    for d, run in (("joint", "baseline1"), ("noskip", "NoSkip")):
        sub = D[d]
        q3[d] = (T[run]["active_until"](150) / 3600,
                 sum(fnum(r["training_time_s"], 0) for r in sub) / 3600,
                 sum(fnum(r["training_time_s"], 0) for r in sub if r["valid_candidate"] != "1") / 3600,
                 sum(fnum(r["measurement_time_s"], 0) for r in sub) / 3600)
        a(f"| {run} | {q3[d][0]:.2f} | {q3[d][1]:.2f} | {q3[d][2]:.2f} | "
          f"{sum(r['training_status'] == 'canceled' or r['skipped'] == '1' for r in sub)} | {q3[d][3]:.2f} | "
          f"{T[run]['failures']} |")
    a("\nTraining status counts: " + "; ".join(
        f"{d}: {dict(Counter((r['training_status'], r['skipped']) for r in D[d]))}" for d in ("joint", "noskip")))
    ep_runs = {}
    for run in ("baseline1", "NoSkip"):
        rs_ = [r for r in rows if r["run"] == run and r["training_cache_hit"] == "0"]
        ep_runs[run] = [sum(int(r["epochs"] or 0) for r in rs_),
                        sum(int(r["epochs"] or 0) for r in rs_ if r["valid_candidate"] == "1"),
                        sum(int(r["epochs"] or 0) for r in rs_ if r["valid_candidate"] != "1")]
    bar_pair("q3_epochs.png", "Q3 training epochs (GPU-speed independent; Colab ran 3.1 vs 7.4 s/epoch)",
             ["all trainings", "valid trials", "non-valid trials (infeasible / FAIL)"],
             ep_runs["baseline1"], ep_runs["NoSkip"], "baseline1 (skip on)", "NoSkip (skip off)", "Epochs", "{:.0f}")
    fronts_plot("q3_fronts.png", "Q3 skip_training on vs off: feasible fronts (basis B)", D["joint"], D["noskip"],
                "skip on (baseline1)", "skip off (NoSkip)", "B")

    # ---------- Q4 ----------
    a("\n## Q4. Window length: baseline1 (L = 1 s) vs half_L (L = 0.5 s), S = 1 s\n")
    a("| Board | Run | trials | feasible | log-mel (ms) | inference median, feasible (ms) | latency median, feasible "
      "(ms) | best F1 | median F1, feasible | median energy A / B (mJ) |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for b in BOARDS:
        for d in ("joint", "half_L"):
            sub = [r for r in D[d] if r["platform"] == b]
            v = [r for r in sub if r["valid_candidate"] == "1"]
            lm = sorted({r["logmel_latency_ms"] for r in sub if r["logmel_latency_ms"]})
            med = lambda k: statistics.median(float(r[k]) for r in v) if v else float("nan")  # noqa: E731
            a(f"| {b} | {d} | {len(sub)} | {len(v)} | {', '.join(lm) or '-'} | {med('inference_latency_ms'):.1f} | "
              f"{med('latency_ms'):.1f} | {max((float(r['objective_f1']) for r in v), default=float('nan')):.4f} | "
              f"{med('objective_f1'):.4f} | {med('energy_mj_A'):.1f} / {med('energy_mj_B'):.1f} |")
    for d in ("joint", "half_L"):
        a(f"\n- {d} RP2040 outcomes: "
          f"{dict(Counter((r['measurement_failure_reason'] or r['measurement_status']) for r in D[d] if r['platform'] == 'RP2040'))}")
        a(f"- {d} mel_bins chosen: {dict(Counter(r['mel_bins'] for r in D[d]))}")
    for r in (r for r in D["half_L"] if r["platform"] == "RP2040" and r["valid_candidate"] == "1"):
        a(f"- half_L feasible RP2040: trial {r['trial_num']}, {r['mel_bins']} mel, inference {r['inference_latency_ms']} ms "
          f"+ log-mel {r['logmel_latency_ms']} ms = {r['latency_ms']} ms; F1 {float(r['objective_f1']):.4f}; energy A "
          f"{float(r['energy_mj_A']):.1f} / B {float(r['energy_mj_B']):.1f} mJ.")
        a(f"  Same inference at L = 1 s would need {float(r['inference_latency_ms']) + 474.743:.1f} ms "
          f"(64-mel 1 s window 474.743 ms) {'> 1000: infeasible' if float(r['inference_latency_ms']) + 474.743 > 1000 else '<= 1000'}.")
    a(f"\nESP32-S3 sleep sensitivity (half_L sleeps S - L - t per period; baseline1 never sleeps): datasheet "
      f"P_sleep midpoint {P_SLEEP_DS * 1e3:.1f} mW vs the INA228 light-sleep reading over USB "
      f"{P_SLEEP_USB * 1e3:.1f} mW (USB-JTAG alive, so an upper bound).\n")
    a("| Run | ESP32-S3 valid | median energy B (mJ) | median B with USB-measured sleep (mJ) | lowest B | lowest B, USB sleep |")
    a("|---|---|---|---|---|---|")
    for d in ("joint", "half_L"):
        v = [r for r in D[d] if r["platform"] == "ESP32-S3" and r["valid_candidate"] == "1"]
        b_ = [float(r["energy_mj_B"]) for r in v]
        u_ = [float(r["energy_mj_B_usb_sleep"]) for r in v]
        a(f"| {d} | {len(v)} | {statistics.median(b_):.1f} | {statistics.median(u_):.1f} | {min(b_):.1f} | {min(u_):.1f} |")
    over = [r for r in D["half_L"] if r["valid_candidate"] == "1" and r["inference_latency_ms"]
            and float(r["inference_latency_ms"]) > 500]
    a(f"- half_L valid rows where compute overlaps listening (inference > S - L = 500 ms): "
      f"{[(r['trial_num'], r['platform']) for r in over]}")
    for basis in BASES:
        fronts_plot(f"q4_fronts_{basis}.png", f"Q4 L = 1 s vs L = 0.5 s: feasible fronts (basis {basis})",
                    D["joint"], D["half_L"], "L = 1 s (baseline1)", "L = 0.5 s (half_L)", basis)
    choice_plot("q4_board_choice.png", "Q4 cumulative trials per board",
                [("L = 1 s (baseline1)", D["joint"]), ("L = 0.5 s (half_L)", D["half_L"])])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, b in zip(axes, BOARDS):
        for k, (d, color, label) in enumerate((("joint", BLUE, "L = 1 s"), ("half_L", ORANGE, "L = 0.5 s"))):
            vals = [float(r["latency_ms"]) for r in D[d] if r["platform"] == b and r["latency_ms"]]
            if vals:
                ax.scatter([k + 0.25 * ((i % 9) - 4) / 4 for i in range(len(vals))], vals, s=14, color=color,
                           alpha=0.6, label=f"{label} (n={len(vals)})")
        ax.axhline(1000, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_xticks([0, 1], ["L = 1 s", "L = 0.5 s"], fontsize=8)
        ax.set_xlim(-0.6, 1.6)
        style(ax, b, "", "log-mel + inference (ms)")
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle("Q4 latency of every measured trial (dashed: the 1,000 ms limit at S = 1 s)", x=0.01, ha="left",
                 fontsize=10.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(HERE / "q4_latency.png", dpi=110)
    plt.close(fig)

    # ---------- Q5 ----------
    a("\n## Q5. Sampler: MOTPE (baseline1) vs NSGA-II (NSGA2), same seed 42\n")
    a("Start-up: MOTPE samples its first 30 trials at random (n_startup_trials 30); NSGA-II's first generation is "
      "its population of 30 random individuals. So 'after start-up' is evaluations 31-150 for both.\n")
    for basis in BASES:
        cj = anytime(D["joint"], basis, lambda r: r["eval_index"])
        cn = anytime(D["nsga2"], basis, lambda r: r["eval_index"])
        a(f"Basis {basis}, HV after 10 / 30 / 60 / 100 / 150: MOTPE "
          + " / ".join(f"{cj[n - 1]:.0f}" for n in (10, 30, 60, 100, 150)) + "; NSGA-II "
          + " / ".join(f"{cn[n - 1]:.0f}" for n in (10, 30, 60, 100, 150))
          + f" ({(cn[-1] - cj[-1]) / cj[-1] * 100:+.1f} %).\n")
        if basis == "B":
            hv_plot("q5_hypervolume.png", "Q5 MOTPE vs NSGA-II: hypervolume vs evaluations (basis B, seed 42)",
                    [(cj, BLUE, "-", "MOTPE (baseline1)"), (cn, ORANGE, "-", "NSGA-II (NSGA2)")], "B",
                    ylim=(5000, 5560))
    a("| Sampler | Board | evals | evals 31-150 (after start-up) | infeasible | infeasible in 31-150 | FAIL | best F1 |")
    a("|---|---|---|---|---|---|---|---|")
    for d in ("joint", "nsga2"):
        for b in BOARDS + ("all",):
            sub = [r for r in D[d] if b == "all" or r["platform"] == b]
            late = [r for r in sub if r["eval_index"] > 30]
            v = [float(r["objective_f1"]) for r in sub if r["valid_candidate"] == "1"]
            a(f"| {d} | {b} | {len(sub)} | {len(late)} | {inf(sub)} | {inf(late)} | "
              f"{sum(r['optuna_state'] == 'FAIL' for r in sub)} | {max(v) if v else float('nan'):.4f} |")
    a("\n| Basis | Sampler | front points | front boards | best F1 | lowest energy (mJ) |")
    a("|---|---|---|---|---|---|")
    for basis in BASES:
        for d in ("joint", "nsga2"):
            pts = points(D[d], basis)
            fr = pareto(pts)
            a(f"| {basis} | {d} | {len(fr)} | {dict(Counter(r['platform'] for *_, r in fr))} | "
              f"{max(f for f, *_ in pts):.4f} | {min(e for _, e, _ in pts):.1f} |")
    h_n = json.load(open(BACKUP / RUNS["NSGA2"][0] / "optuna_history.json"))["trials"]
    same_n = [hist["baseline1"][i]["params"] == h_n[i]["params"] for i in range(150)]
    a(f"\n- Identical proposals baseline1 vs NSGA2: {sum(same_n)} of 150 "
      f"(trials {[i + 1 for i, x in enumerate(same_n) if x][:10]}{'...' if sum(same_n) > 10 else ''}).")
    a("- NSGA2 had one manual restart: trials 83-86 failed on the ESP32-S3 (the worker saw no rows for 31 min), the "
      "study was interrupted and restarted from 82 finalized trials; those four FAILs are not in its report.")
    fronts_plot("q5_fronts.png", "Q5 MOTPE vs NSGA-II: feasible fronts (basis B, seed 42)", D["joint"], D["nsga2"],
                "MOTPE (baseline1)", "NSGA-II (NSGA2)", "B")
    choice_plot("q5_board_choice.png", "Q5 cumulative trials per board (seed 42)",
                [("MOTPE (baseline1)", D["joint"]), ("NSGA-II (NSGA2)", D["nsga2"])])
    bar_pair("q5_infeasible.png", "Q5 infeasible evaluations per board, after start-up (31-150)",
             list(BOARDS), [inf([r for r in D["joint"] if r["platform"] == b and r["eval_index"] > 30]) for b in BOARDS],
             [inf([r for r in D["nsga2"] if r["platform"] == b and r["eval_index"] > 30]) for b in BOARDS],
             "MOTPE (baseline1)", "NSGA-II (NSGA2)", "Evaluations", "{:.0f}")

    # ---------- totals ----------
    a("\n## Totals\n")
    a(f"- trials.csv rows (every report row of every run folder): {len(rows)}.")
    a(f"- Hardware evaluations in the compared designs (excluding separate's original Pi segment): "
      f"{sum(r['design'] != 'excluded' for r in rows)} in {len(DESIGNS)} designs; "
      f"FAIL {sum(r['optuna_state'] == 'FAIL' and r['design'] != 'excluded' for r in rows)}.")

    # ---------- time ----------
    a("\n## Host time per run\n")
    a("| Run | first study start → last tell (UTC) | active host time to its last trial (h) | host failures (incl. manual interrupts) |")
    a("|---|---|---|---|")
    for run, t in T.items():
        a(f"| {run} | {t['start']:%m-%d %H:%M} → {t['end']:%m-%d %H:%M} | {t['active_until'](max(t['told'])) / 3600:.2f} "
          f"| {t['failures']} |")
    (HERE / "summary_tables.md").write_text("# Generated tables (compare_runs.py)\n\n" + "\n".join(L) + "\n")
    print("wrote trials.csv, summary_tables.md,", " ".join(sorted(x.name for x in HERE.glob("q*.png"))))


if __name__ == "__main__":
    main()
