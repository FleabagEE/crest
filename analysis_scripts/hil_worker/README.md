<!--
Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
SPDX-License-Identifier: BSD-3-Clause
-->

# NAS Hardware Worker

[`crest.hil_worker`](../../src/crest/hil_worker.py) is the hardware side of the
course project's platform-aware NAS. It follows the course repo's
`Hardware_Integration_Guide.md` (`crest_integration` branch). The host (Colab)
publishes one dummy int8 model at a time into a shared run folder. The worker
measures it on the requested board and writes the hardware columns of
`report.csv`.

```bash
python -m crest.hil_worker <run_dir> --protocol <crest_integration>/nas/protocol.py \
  --pi-host <pi-host> --pi-user <user>            # RP2040 / ESP32-S3 found by USB ID
python -m crest.hil_worker <run_dir> --protocol ... --mock mock.yaml   # no hardware
```

Set `ARDUINO_CLI_BIN` to a wrapper that adds `--jobs 4` on memory-limited WSL
hosts.

## What it does per request

1. Takes the last `report.csv` row with `trial_status=active` and
   `measurement_status=pending`. It waits until `trial_NNN_config.json` and
   `trial_NNN_dummy.tflite` exist and match the row: `run_id`, `trial_num`,
   `attempt_id`, platform, dummy SHA-256 (JSON, CSV and file), the manifest's
   `cache_fingerprint` and mel count. Each `(run_id, trial_num, attempt_id)` is
   measured once.
2. Writes the trial's `crest_logmel_norm.h` from the manifest and the model,
   checking the model's input quantization against the request.
3. Dispatches to the board in the request
   ([`crest.hil_backends`](../../src/crest/hil_backends.py)):
   - RP2040 / ESP32-S3 through the latency bench. Ops are checked against the
     sketch's resolver first. The arena grows on `arena_too_small`, and the
     ESP32-S3 falls back to a PSRAM arena.
   - Pi 4 at 1 thread, LiteRT + XNNPACK; the `performance` governor is checked,
     never changed.

   Default: 10 timed runs after 3 warm-up runs, median.
4. Fills `logmel_latency_ms` (whole-window time from
   `../energy/preprocessing.yaml`), `inference_latency_ms`, `latency_ms` and
   `energy_mj` (streaming design, `estimated`) through
   [`crest.worker_measurement`](../../src/crest/worker_measurement.py). A
   trial passes only if `latency_ms <= 1000 * S_s`; otherwise it is
   `infeasible` / `latency_limit` with the latency fields still filled.
5. Writes once through [`crest.worker_results`](../../src/crest/worker_results.py),
   the only writer, which uses the host's own `Report.measurement()`. A row
   that timed out or was replaced (restart with a new attempt ID) meanwhile is
   discarded, never overwritten.

The CSV schema, hardware columns, lock and commit rules come from the host's
`nas/protocol.py`, loaded at runtime
([`crest.nas_protocol`](../../src/crest/nas_protocol.py)), so they can't drift.

Failure tokens: `ram_limit`, `flash_limit`, `unsupported_operator`,
`latency_limit` (infeasible); `connection_error`, `build_error`,
`invoke_error`, `board_config_error`, `request_mismatch`,
`missing_logmel_timing`, `worker_error` (error).

`peak_ram_bytes`: the MCUs report static RAM including the *used* tensor arena
(the unused part of the oversized arena is subtracted; a PSRAM arena is added).
The Pi reports the LiteRT runner's peak RSS increase. `flash_bytes`: the MCUs
report the firmware image, the Pi the `.tflite` size.

## Live test with the sample package (2026-11-27)

`deployment/sample_64/publish.py` (unchanged, `--timeout 1200`, because an
RP2040 build + upload takes several minutes) against a fresh local folder. All
three boards were attached at once (MCUs found by USB VID:PID). Each request is
the same 1,400,320-MAC depthwise dummy model.

| Run | Trial | Board | Status | Log-mel ms | Inference ms (median of 10) | latency_ms | Energy mJ (estimated) | Peak RAM B | Time s |
|---|---|---|---|---|---|---|---|---|---|
| 002 | 001 | RP2040 | infeasible, latency_limit | 474.6 | 557.63 | 1,032.2 | - | 182,140 | 334 |
| 002 | 002 | ESP32-S3 | valid | 64.7 | 78.04 | 142.7 | 247.5 | 177,464 | 48 |
| 002 | 003 | Pi4 (1T) | valid | 10.06 | 0.93 | 10.99 | 2,812.2 | 10,964,992 | 2.7 |
| 001 | 003 | Pi4 | error, connection_error | - | - | - | - | - | 2.6 |

Run 001 matched run 002 on both MCUs (RP2040 557.636 vs 557.631 ms, ESP32-S3
78.042 vs 78.042 ms). Its Pi request failed because the Pi was unreachable,
which the worker reported as `connection_error` without values. The host's
own `constraint_failure()` agrees with every run-002 row (RP2040
`latency_limit`, the others pass).

Artifacts: `results/live/hardware-test-00{1,2}/report.csv`,
`results/hardware-test-00{1,2}_{worker,publish}.log`,
`results/hardware-test-00{1,2}/worker_journal.jsonl`. The Pi's address in the
run-001 journal is replaced by `<pi-host>`.
