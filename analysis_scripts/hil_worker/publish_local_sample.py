# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Republish a NAS sample run to a fresh local HIL folder, one request at a time.

Like the course repo's ``deployment/sample_64/publish.py``, but for any sample
run folder (``config.txt``, ``report.csv``, ``features_<mel>/manifest.json``,
``trial_NNN_config.json`` + ``trial_NNN_dummy.tflite``), e.g. Ping-Hung's
``mel_128`` pilot. The source folder is only read.

For each trial: write an active / pending row (the source row with the
hardware, training and objective columns cleared), then the dummy model, then
the request JSON (with the new run and attempt IDs), wait for the worker's
terminal measurement, and finalize the row as a measurement-only sample. The
new ``config.txt`` sets ``settings.environment.measurement: HIL``, so the
worker (which skips proxy studies) measures it. Uses the host's own
``Report`` from ``--protocol``.

    python analysis_scripts/hil_worker/publish_local_sample.py SAMPLE_DIR DEST_DIR \\
        --protocol <crest_integration>/nas/protocol.py [--timeout 120]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import uuid
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from crest import nas_protocol  # noqa: E402

CLEARED_HOST_COLUMNS = ("valid_candidate", "skipped", "training_status", "training_cache_hit", "val_accuracy_fp32",
                        "val_accuracy", "macro_f1", "test_accuracy", "test_macro_f1", "epochs", "training_time_s",
                        "total_trial_time_s", "objective_f1", "objective_energy_mj", "training_failure_reason")


def main() -> int:
    """Publish every trial with a dummy model, waiting for each result."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sample", type=Path, help="Sample run folder (read only).")
    parser.add_argument("dest", type=Path, help="New local run folder (must not exist).")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=120.0, help="Seconds to wait per request.")
    parser.add_argument("--poll", type=float, default=0.5)
    args = parser.parse_args()
    p = nas_protocol.load_protocol(args.protocol)

    config = yaml.safe_load((args.sample / "config.txt").read_text(encoding="utf-8"))
    source_rows = p.Report(args.sample, config["run_id"]).read()
    args.dest.mkdir(parents=True, exist_ok=False)
    config["run_id"] = run_id = str(uuid.uuid4())
    config["settings"]["environment"]["measurement"] = "HIL"
    p.atomic(args.dest / "config.txt", yaml.safe_dump(config, sort_keys=False).encode())
    for manifest in args.sample.glob("features_*/manifest.json"):
        (args.dest / manifest.parent.name).mkdir()
        shutil.copyfile(manifest, args.dest / manifest.parent.name / "manifest.json")
    report = p.Report(args.dest, run_id)

    number = 0
    for source in source_rows:
        base = f"trial_{int(source['trial_num']):03}"
        model = args.sample / f"{base}_dummy.tflite"
        request_path = args.sample / f"{base}_config.json"
        if not model.exists() or not request_path.exists():
            continue
        number += 1
        attempt = str(uuid.uuid4())
        request = json.loads(request_path.read_text(encoding="utf-8"))
        request.update(run_id=run_id, trial_num=number, attempt_id=attempt)
        row = {**source, **{k: "" for k in p.HW}, **{k: "" for k in CLEARED_HOST_COLUMNS},
               **p.fields(dict(run_id=run_id, trial_num=number, attempt_id=attempt, trial_status="active",
                               measurement_status="pending", restart_count=0))}
        report.change(number, None, row)
        new_base = f"trial_{number:03}"
        shutil.copyfile(model, args.dest / f"{new_base}_dummy.tflite")
        p.write_json(args.dest / f"{new_base}_config.json", request)
        print(f"Published {new_base} ({source['platform']}, {request['mel_bins']} mel) in {args.dest}", flush=True)
        result = report.wait(row, time.monotonic() + args.timeout, args.poll)
        final = {**result, **p.fields(dict(trial_status="finalized", training_status="error",
                                           training_failure_reason="measurement_only_sample"))}
        report.change(number, result, final)
        report.prefix.append(final)
        print(f"{new_base}: {result['measurement_status']} {result['measurement_failure_reason']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
