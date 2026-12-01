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

The worker only acts on studies whose `config.txt` has
`settings.environment.measurement: HIL` (proxy studies write their own
results). Other studies are skipped and logged once (`not_hil_study`).

1. Takes the last `report.csv` row with `trial_status=active` and
   `measurement_status=pending`. It waits until `trial_NNN_config.json` and
   `trial_NNN_dummy.tflite` exist and match the row (HIL_write.md step 3):
   `run_id`, `trial_num`, `attempt_id`, platform, `mel_bins` and
   `architecture_id` between row and request, and the model file's SHA-256
   against both the CSV `model_hash` and the JSON `dummy_sha256`. It also
   checks the manifest's `cache_fingerprint` and mel count. Each
   `(run_id, trial_num, attempt_id)` is measured once.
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
   `energy_mj` (streaming design; power per board, see "Energy power source") through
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

Failure reasons follow Ping-Hung's worker spec (HIL_write.md, crest_integration
`22e7eaa`). The finer worker cause is kept in the journal as `bench_reason`
(the latency bench's own reason) or `worker_reason`.

| Status / reason | When |
|---|---|
| infeasible / `ram_limit` | every allowed arena failed (RP2040 up to the 225,000 B static-RAM cap; ESP32-S3 internal SRAM up to 232 KiB, then PSRAM): `arena_too_small`, `ram_overflow`, `psram_alloc_failed`. RAM_pass=0 |
| infeasible / `flash_limit` | `flash_overflow` at link time |
| infeasible / `unsupported_operator` | the model uses an op the board's sketch does not register (checked before building) |
| infeasible / `latency_limit` | whole-window log-mel + inference > 1000 x S, or no time left to sleep when S > L; latency fields kept |
| infeasible / `energy_limit` | energy over the request's `energy_limit_mj`; energy kept |
| error / `compile_error` | `compile_failed` |
| error / `deployment_error` | `upload_failed`; the bench produced no result; worker-side problems before measuring (`worker_reason`: `request_mismatch` (model input quantization differs from the request), `governor` (Pi not on `performance`), `no_backend`, `worker_exception`) |
| error / `inference_error` | `invoke_failed` / `warmup_invoke_failed` (RAM_pass=1: the arena had allocated); Pi runner failure |
| error / `device_timeout` | `timeout_no_telemetry` (the bench's bounded serial timeout) |
| error / `connection_error` | no serial port for the board; Pi SSH / transfer failure after all retries |
| error / `missing_frontend_latency` | no log-mel timing for the board, threads, mel count or window (latency blank) |
| error / `missing_energy` | latency known, no power model (latency kept, energy blank) |
| error / `invalid_measurement` | inference time nonfinite or negative, or per-run samples inconsistent with it |

`peak_ram_bytes` is **blank by default** (`--report-peak-ram` fills it) until its
scope is agreed with the host. Its value is always in the journal
(`peak_ram_bytes_measured`). MCUs: static RAM including the *used* tensor arena
(the unused part of the oversized arena is subtracted; a PSRAM arena is heap
memory, not in static DRAM, so it is added once). Pi: the LiteRT runner's
peak RSS increase. `flash_bytes`: the MCUs report the firmware image, the Pi the
`.tflite` size.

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

## MCU build cache (2026-11-27)

The MCU backends stage every trial into one persistent candidate directory per
board, `results/build_cache/<board>/crest_candidate`, and keep arduino-cli's
build path. The mbed / ESP32 core and the TFLM library objects are reused,
and only the restaged sketch and `model.cc` recompile. The cache persists
across trials *and* runs. `--no-build-cache` restores a fresh directory per
trial; `--build-cache DIR` moves it.

[`check_build_cache.py`](check_build_cache.py), compile only (model A primes
the cache, model B is built cold and then warm):

| Board | Cold compile | Warm compile | Images |
|---|---|---|---|
| RP2040 | 361.1 s | 13.3 s | `.bin` / `.uf2` / `.hex` byte-identical |
| ESP32-S3 | 34.5 s | 14.1 s | `.bin` differs in 67 of 1,016,032 bytes: the ESP-IDF build time (`__TIME__`), `app_elf_sha256` and the image checksum/SHA-256 over it, as in any two builds |

Per-trial `measurement_time_s` with `publish.py` on the sample package (same
dummy model, same settings: 10 timed runs after 3 warm-up, same arena logic):

| | Run 001 (old code) | Run 002 (old code) | Run 003 (new, empty cache) | **Run 004 (new, warm cache)** |
|---|---|---|---|---|
| RP2040 | 251.2 s | 334.2 s | 319.8 s | **34.4 s** (bench 30.2 s, of which upload 19.1 s) |
| ESP32-S3 | 70.0 s | 48.4 s | 54.2 s | **18.5 s** (bench 18.3 s, upload 5.6 s) |
| Pi4 | (error) | 2.7 s | 2.2 s | (error) |
| RP2040 inference median | 557.636 ms | 557.631 ms | 557.647 ms | 557.650 ms |
| ESP32-S3 inference median | 78.042 ms | 78.042 ms | 78.043 ms | 78.043 ms |

Peak RAM and flash are identical in all runs (RP2040 182,140 / 365,044 B,
ESP32-S3 177,464 / 1,004,504 B). Run 004's Pi request was a
`connection_error`: an SSH connect timeout during a short Wi-Fi drop. The Pi
was reachable again right after, without a reboot.

### Warming the cache before a run

Only the first trial after the cache is created pays for a full build. Do that
build ahead of time, compile only, with no board attached:

```bash
ARDUINO_CLI_BIN=<arduino-cli wrapper with --jobs 4> \
  python -m crest.hil_warm_cache --model <any int8 .tflite, e.g. sample_64/trial_001_dummy.tflite>
python -m crest.hil_warm_cache --run-dir <run folder>   # its first trial_*_dummy.tflite
```

It builds through the same candidate directory, run counts (`--runs 10
--warmup 3`, the worker's defaults; they are compile flags and select the
build path) and board options a trial uses. The ESP32-S3 gets both its
internal-SRAM and its PSRAM-arena builds. If you change the worker's `--runs`,
`--warmup` or `--build-cache`, pass the same values here.

Check on a fresh cache directory (2026-11-27):

| Build | First warm (cold) | Second warm, different model |
|---|---|---|
| RP2040 | 234.8 s | 10.9 s |
| ESP32-S3, internal SRAM | 35.8 s | 15.6 s |
| ESP32-S3, PSRAM arena | 31.0 s | 19.5 s |

## Pi link retries

The Pi sits on a Wi-Fi hotspot that drops for a few seconds now and then
(two `connection_error` trials in the live tests). A Pi request now retries:

- the SSH session / governor check failing to connect;
- a failed model upload;
- a measurement with no telemetry.

Up to `--pi-attempts` (default 4) attempts, waiting `--pi-backoff-s` (default
2, 5, 10 s) between them, before reporting `connection_error`. Each retry is
logged as a warning and listed in the trial's journal entry
(`details.board.retries`). A governor other than `performance` and a failed
invocation are not retried.

## Fixed runtime overhead per board (for the host's RAM estimate)

The host estimates RAM as live activations + weights (if `weights_in_ram`) +
`fixed_runtime_overhead_bytes` (currently 0 for every board). Below is what a
deployed 1 s window pipeline adds besides the model, measured where possible
(2026-11-29).

**Front end, measured.** Symbol sizes from the golden-test firmware
(`nm -S`; the same on both MCUs). The constant tables are in flash
(`.flash.rodata` on the ESP32-S3, `.rodata` on the RP2040) and take no RAM.

| RAM component | 64 mel | 128 mel | Source |
|---|---|---|---|
| kissfft q31 state (reserved; kissfft needs 5,396) | 8,192 | 8,192 | `g_fft_state` |
| windowed frame, FFT in, FFT out, power, edge-frame buffer, cfg | 8,564 | 8,564 | `g_windowed` 1,600 + `g_fft_in` 2,048 + `g_fft_out` 2,056 + `g_power` 2,056 + `frame_at::edge` 800 + 4 |
| one frame's log-mel (int32 Q16) | 256 | 512 | caller buffer |
| **front-end working RAM** | **17,012** | **17,268** | |
| stack, deepest chain `frame -> kiss_fftr -> kiss_fft_stride -> kf_work x4` | RP2040 1,480 / ESP32-S3 800 | same | `-fstack-usage` with each board's compiler; budget 2,048 / 1,024 |
| flash: filter + Hann + log2 tables + normalization tables | 4,232 | 5,652 | not RAM |

**Audio and feature buffers depend on the pipeline design** (not built yet; the
only capture code is the power firmware's 512-sample mic buffer):

| Component | Streaming (frames computed per hop; the energy model) | Batch (log-mel after the window; the latency rule's timing) |
|---|---|---|
| PCM | 400-sample history 800 + mic read buffer 1,024 = 1,824 | two 1 s windows (capture the next while processing) 64,000 + 1,024 = 65,024 |
| int8 feature window (101 x mel bins) | kept outside the arena, which TFLM reuses: 6,464 / 12,928 | written straight into the input tensor before invoke: 0 |

**Totals (bytes)**, front end + audio + features + stack budget, and with the
measured runtime base (static RAM of the latency sketch without the arena:
RP2040 50,512, ESP32-S3 46,028; ESP32-S3 with the 14-op resolver):

| Board | Design | Front end + audio, 64 mel | 128 mel | + runtime base, 64 mel | 128 mel |
|---|---|---|---|---|---|
| RP2040 | streaming | 27,348 | 34,068 | **77,860** | **84,580** |
| RP2040 | batch | 84,084 | 84,340 | 134,596 | 134,852 |
| ESP32-S3 | streaming | 26,324 | 33,044 | **72,352** | **79,072** |
| ESP32-S3 | batch | 83,060 | 83,316 | 129,088 | 129,344 |
| Pi4 | - | front-end process RSS not measured yet (Pi offline) | | LiteRT runner RSS growth ~10.96 MB (sample dummy, includes the interpreter and XNNPACK) | |

Notes:
- **Which column the host uses** depends on what the overhead should cover. If
  `estimated_ram_bytes` is meant to predict the board's whole RAM, use the
  "+ runtime base" columns. The MCU weights stay in flash.
- The FFT state could shrink by 2,796 B (8,192 reserved vs 5,396 needed).
- The host's activation peak is not the TFLM arena: the RP2040 arena adds
  scratch, per-channel quantization data and ~2 KiB. The ESP-NN arena was
  1.0-2.7x the RP2040 estimate on the model grid.
- **RAM_pass includes the streaming overhead** (decided 2026-11-29,
  `FRONTEND_OVERHEAD_BYTES` in `crest/hil_backends.py`). RAM_pass=1 only if
  static RAM with the arena at its used size + the streaming row above fits:
  RP2040 225,000 B (CREST cap), ESP32-S3 284,404 B internal DRAM (link limit).
  On the ESP32-S3, an internal arena that fits alone but not with the front end
  moves to PSRAM. Otherwise the result is `infeasible` / `ram_limit`, with the
  measured inference time in the journal (`inference_s_measured`). The Pi's
  front end is negligible next to its 4 GiB and is not added.
- The host's `ram_platform_kib` (RP2040 256 KiB, ESP32-S3 512 KiB) is a
  normalization reference. The worker's actual limits are RP2040 225,000 B
  static RAM (CREST cap) and ESP32-S3 232 KiB internal arena plus PSRAM.

## Method record

Every `measure_done` journal entry has `details.method`:

- board, runtime and clock, threads;
- memory policy and RAM_pass scope;
- repetitions and aggregation (median of 10 timed runs after 3 warm-up runs);
- how the front-end latency was obtained: the **per-board log-mel table**
  (`preprocessing.yaml`, the exact entry and its measurement note), **not timed
  per trial**, because the front end doesn't depend on the model;
- the energy method and `power_source` (streaming mode model, midpoint; see below).

## Energy power source

| Board | Default power | `energy_source` |
|---|---|---|
| ESP32-S3 | INA228 measurements (`../energy/board_power_measured.yaml` `P_active` / `P_listen` blocks: 440.4 / 302.7 mW at USB VBUS, 2026-11-29) | `measured` when S = L; `estimated` when S > L (P_sleep stays on the datasheet) |
| RP2040, Pi4 | datasheet ranges (`../energy/board_power.yaml`) | `estimated` |

`energy_source` is `measured` only when every power value the window uses was
measured (`crest.worker_energy._uses_only_measured`). `--datasheet-power`
selects the datasheet ranges for every board (the earlier behaviour).

## Board hangs: watchdog and recovery check

- **Watchdog** (`sketches/crest_inference_latency.ino`, `CREST_WATCHDOG_MS`):
  armed after `START`, fed after every `Invoke()`. ESP32-S3: IDF task watchdog,
  30 s. RP2040: pico-sdk watchdog, 8 s (hardware limit ~8.3 s). A hung or
  crashed inference reboots the board. After the reboot the sketch prints
  `status=infeasible reason=watchdog_reset` (or `panic_reset`) next to
  `DUT READY`. The bench reconnects to the re-enumerated port, reads that
  reason, and the worker reports `error` / `inference_error`. Verified on the
  ESP32-S3 with `CREST_TEST_HANG=1` and a 5 s watchdog. The RP2040 path
  compiles and links but is untested on hardware.
- **Clean failure:** the bench stops as soon as the sketch prints a
  `status=infeasible` line (before, it waited out the whole serial timeout,
  ~10 min per failed arena on the ESP32-S3). It also reopens a serial port
  that dropped mid-run; if the port never returns, the result is
  `connection_error`.
- **Reboot after a reconnect (replug, power loss):** if the reopened board
  shows a plain `DUT READY` (no reset-reason line within 1.5 s), it rebooted
  without a fault and still has the firmware and model, so the bench sends
  `START` once more and measures again; only the second run's lines count.
  If it then reboots or drops again, the attempt ends at once (`HIL_RESUME_FAILED`)
  as `error` / `connection_error` instead of waiting for the bench timeout.
  A `DUT READY` followed by `reason=watchdog_reset` / `panic_reset` stays
  `inference_error` (no resend). The journal gets `dut_resumed_after_reboot`,
  `dut_resume_failed`, `dut_reconnect_failed` or `dut_reconnected`, and the
  details `board.serial_recovery`.
- **Linker overflows:** any `region ... overflowed by N bytes` line is an
  overflow: flash-mapped regions (`FLASH`, `irom*`, `drom*`, the ESP32's
  `iram0_2_seg`) are `flash_limit`; every other region (`RAM`, the ESP32's
  `dram0_0_seg`, `iram0_0_seg`, ...) is a RAM overflow, handled like the
  RP2040's (ESP32-S3: internal SRAM first, then the PSRAM arena; then
  `infeasible` / `ram_limit`). N and the region go to the journal
  (`board.linker_overflow`), not to report.csv.
- **Arena retries** use TFLM's `missing: N`: next arena = current + N + 4 KiB,
  moving to PSRAM once that exceeds 232 KiB on the ESP32-S3.
- **Bench timeout:** each bench run (compile + upload + warm-up + timed runs)
  runs in its own process group and is killed as a group after
  `--esp32-bench-timeout-s` (90 s) or `--rp2040-bench-timeout-s` (100 s) ->
  `error` / `device_timeout` (journal `bench_reason=bench_timeout`). Both stay
  under the host's `measurement_timeout_s` (120 s in the sample config). Warm
  attempts took 18-65 s (ESP32-S3) and ~30 s (RP2040); a **cold RP2040 compile
  took 316 s**, so warm the build cache first (`crest.hil_warm_cache`) or raise
  the limit. An ESP32-S3 trial that falls back to PSRAM runs two attempts, each
  with its own limit. Ctrl+C kills the bench group too.
- **Leftover benches / busy port:** a `kill -9` of the worker cannot kill the
  bench's group, so at startup and before every dispatch the worker looks for
  latency-bench processes for the board (`/proc/*/cmdline`) and other processes
  holding its serial port (`/proc/*/fd`). If any exist it logs a `WARNING`
  (journal `board_busy`, then `board_free`), does **not** dispatch and writes
  nothing: the row stays `pending` (the host's own timeout applies), so a
  busy port is never recorded as the model's `deployment_error`. Nothing is
  killed automatically.
- **Stray temp files:** at startup the worker warns about `tmp*` files in the
  run folder (left when a write was killed between `nas/protocol.py`'s temp
  write and its rename). They are listed in the journal (`stray_tmp_files`) and
  never deleted by the worker.
- **Recovery check (guard 2):** after an MCU `device_timeout`,
  `inference_error`, `connection_error` or `deployment_error`, the worker waits
  up to `--recover-wait-s` (30 s) for the board's USB ID to reappear. If it
  doesn't, the board is quarantined: an `ALERT` goes to the log and the
  journal (`ALERT_board_unavailable`), and later requests for that platform
  get `error` / `connection_error` without being dispatched. When the board
  reappears it is released automatically (`board_released`).
