# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Measure the NAS v1 log-mel front end on the Raspberry Pi 4.

Copies a crest_integration ``nas/`` package (``--nas-repo``), the feature
cache's ``manifest.json`` and ``pi_logmel_nas_timing.py`` to
``~/<remote_dir>/logmel_nas/`` on the Pi, checks that every core uses the
``performance`` governor (aborts otherwise, without changing it), and runs the
timing with ``--threads``. Records ``vcgencmd get_throttled`` and the
temperature before and after each run, and compares the Pi's int8 input for a
fixed chirp with the host's (same code, possibly different library versions).
Writes ``results/pi_logmel_nas_timing_<timestamp>.json``.

Nothing is installed on the Pi: ``--python`` must have numpy, librosa,
soundfile and PyYAML.
"""

from __future__ import annotations

import argparse
import base64
import json
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for _path in (REPO_ROOT / "src", SCRIPT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from crest.microcontrollers.raspberry_pi4 import RaspberryPi4Device, run_command  # noqa: E402
from run_pi_logmel_timing import parse_kv, throttle_state  # noqa: E402
from run_rpi4_latency_bench import DEFAULT_RESULTS_DIR, check_governors  # noqa: E402

PI_SCRIPT = SCRIPT_DIR / "pi_logmel_nas_timing.py"


def main() -> int:
    """Copy, run, compare and summarize."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", required=True)
    parser.add_argument("--user", default=None)
    parser.add_argument("--python", default="crest-litert/bin/python", help="Interpreter on the Pi (relative to home).")
    parser.add_argument("--remote-dir", default="crest_rpi4")
    parser.add_argument("--nas-repo", type=Path, required=True, help="Directory containing crest_integration's nas/.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input-scale", type=float, required=True)
    parser.add_argument("--input-zero-point", type=int, required=True)
    parser.add_argument("--threads", type=int, nargs="+", default=[1])
    parser.add_argument("--mel-bins", type=int, default=64, help="Mel bins (the manifest must match).")
    args = parser.parse_args()

    device = RaspberryPi4Device(device_options={"host": args.host, "user": args.user, "python": args.python,
                                                "remote_dir": args.remote_dir})
    session = check_governors(device, "performance")
    print(f"session check: {session}", flush=True)
    if not session["ok"]:
        reason = session.get("error") or f"governors {session.get('governors')}"
        print(f"ABORT: Pi not reachable or not every core on the 'performance' governor ({reason}); nothing was run.")
        return 3
    remote = f"{args.remote_dir}/logmel_nas"
    prep = device._ssh(f"rm -rf {shlex.quote(remote)} && mkdir -p {shlex.quote(remote)}", 30)
    if prep.returncode != 0:
        print(prep.stderr)
        return 1
    copy = run_command(["scp", "-o", "BatchMode=yes", "-q", "-r", str(args.nas_repo / "nas"), str(args.manifest),
                        str(PI_SCRIPT), f"{device.options.destination}:{remote}/"], 120)
    if copy.returncode != 0:
        print(copy.stderr)
        return 1

    # The remote command runs from inside `remote`, so the manifest is a bare file name there.
    common = ["--manifest", args.manifest.name, "--input-scale", repr(args.input_scale),
              "--input-zero-point", str(args.input_zero_point), "--mel-bins", str(args.mel_bins)]
    host = subprocess.run([sys.executable, str(PI_SCRIPT), "--nas-dir", str(args.nas_repo), "--manifest",
                           str(args.manifest), "--input-scale", repr(args.input_scale), "--input-zero-point",
                           str(args.input_zero_point), "--mel-bins", str(args.mel_bins),
                           "--frame-runs", "5", "--window-runs", "3", "--warmup", "1"],
                          capture_output=True, text=True, check=True)
    host_kv = parse_kv(host.stdout)
    host_ref = np.frombuffer(base64.b64decode(host_kv["check_b64"]), np.int8)

    report = {"session": session, "host_versions": {k: host_kv.get(k) for k in ("numpy", "librosa", "python")},
              "input_scale": args.input_scale, "input_zero_point": args.input_zero_point,
              "manifest": str(args.manifest), "mel_bins": args.mel_bins, "runs": {}}
    for threads in args.threads:
        before = throttle_state(device)
        cmd = (f"cd {shlex.quote(remote)} && ~/{shlex.quote(args.python)} pi_logmel_nas_timing.py --nas-dir . "
               + " ".join(shlex.quote(c) for c in common) + f" --threads {threads}")
        result = device._ssh(cmd, 900)
        after = throttle_state(device)
        values = parse_kv(result.stdout)
        if result.returncode != 0 or "check_b64" not in values:
            print(result.stdout[-2000:], result.stderr[-3000:])
            return 1
        pi = np.frombuffer(base64.b64decode(values.pop("check_b64")), np.int8)
        diff = np.abs(pi.astype(np.int32) - host_ref.astype(np.int32))
        run = {k: (float(v) if k.endswith(("median", "min", "p95")) else v) for k, v in values.items()}
        run.update(throttled_before=before.get("throttled"), throttled_after=after.get("throttled"),
                   temp_before=before.get("temp"), temp_after=after.get("temp"),
                   check_int8_differ_vs_host=float((diff > 0).mean()), check_int8_max_diff_vs_host=int(diff.max()))
        report["runs"][str(threads)] = run
        print(f"threads={threads}: 1 s window {run['window_1s_us_median']:.1f} us (p95 {run['window_1s_us_p95']:.1f}), "
              f"2 s window {run['window_2s_us_median']:.1f} us, "
              f"0.5 s window {run.get('window_0.5s_us_median', float('nan')):.1f} us, frame {run['frame_us_median']:.1f} us; "
              f"pi numpy {run.get('numpy')} librosa {run.get('librosa')}; int8 vs host differ "
              f"{run['check_int8_differ_vs_host'] * 100:.3f}% (max {run['check_int8_max_diff_vs_host']}); "
              f"throttled {run['throttled_before']} -> {run['throttled_after']}, "
              f"temp {run['temp_before']} -> {run['temp_after']}", flush=True)
    tag = "" if args.mel_bins == 64 else f"{args.mel_bins}mel_"
    out = DEFAULT_RESULTS_DIR / f"pi_logmel_nas_timing_{tag}{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"results: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
