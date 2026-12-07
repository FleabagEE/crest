# HIL NAS runs, December 2026: what the six runs show

Runs (150 hardware evaluations each; one run per configuration):

| Run | Design | Differs from baseline1 in |
|---|---|---|
| baseline1 | joint, TPE (MOTPE), L = 1 s, S = 1 s, skip_training on | (reference) |
| separate | 3 independent TPE studies, 50 per board (Pi segment = separate_Pi) | hw_selection; 10 start-up trials per board |
| random | joint, Random sampler | sampler |
| NoSkip | joint, TPE, skip_training off | skip_training |
| half_L | joint, TPE, L = 0.5 s, S = 1 s | L_s (and the 0.5 s feature cache) |

Files: `summary_tables.md` (every generated table), `trials.csv` (one row per trial; `run`, `design`,
`segment`, `eval_index`, v3 outcome, Optuna state, FAIL cause, written energy and both recomputed
energies), `q1_*`…`q4_*.png`, and `compare_runs.py`, which regenerates everything. It is read-only on
`~/hil3_results/` and the worker journals and writes only to this folder.

**Energy in every figure and table is recomputed** from each valid row's measured inference time with the
current worker energy model (`crest.worker_energy`, `259a468`):

- **Basis A**: datasheet power on all boards.
- **Basis B**: measured ESP32-S3 active/listen (INA228) + datasheet sleep; RP2040 and Pi datasheet. This
  is the default in the figures; each figure's footer names its basis.

Written energies are kept in `trials.csv` (`energy_mj_written`) but are never compared across runs. In
particular, half_L's ESP32-S3 energy is labelled *estimated* (it uses datasheet P_sleep) and is compared
with baseline1 only on basis A or B, never with baseline1's written *measured* numbers. For the
S = L runs, basis B equals the written energy, and basis A is about 22 % lower on the ESP32-S3.
Pi 4 and RP2040 energy is the same on both bases.

Ties: |ΔF1| < 0.02 is treated as a tie. **Measured training noise is about that size** (see Q3): the
same architecture trained in two runs differs by a median of 0.016, with a 90th percentile of 0.035 and
a maximum of 0.050. So any F1 gap below about 0.035 is within what retraining alone produces.

## 0. Integrity and settings (all six runs pass)

- **Report integrity:**
  - every report has contiguous trial numbers, no duplicate (trial, attempt), every row `finalized`, and
    no `pending` rows;
  - `latency_ms` = log-mel + inference on every measured row;
  - the host's own `verify_outcome()` (`6cba574`, policy v3) accepts every row;
  - no stray `report*`/`tmp*` files in the Drive folders, except a `report.gsheet` in `separate/` (a
    Google Sheets file someone opened, not a protocol file).
- **Re-dispatches** (`restart_count` = 1, a host restart re-sent the trial's hardware request,
  `nas/run.py:358`): random 9, 81; NoSkip 1, 55, 103; half_L 137.
- **Backups:** all six folders already had `report.csv`, `config.txt`, `nas.log` and
  `optuna_history.json`, byte-identical (sha256) to the Drive run folders, so nothing needed copying.
- **Settings** (every `Study host=` line and every `config.txt`):
  - the same everywhere: epochs 55, patience 10, monitor `val_accuracy`, sampler seed 42, mel_bins
    [64, 128], TensorFlow 2.15.1, energy reference 7,500 mJ, policy v3;
  - the intended differences: sampler Random (random), `skip_training` false (NoSkip), L_s 0.5 (half_L,
    with its own 0.5 s feature fingerprints), `hw_selection` separate (separate);
  - also different: `measurement_timeout_s` 180 in baseline1 vs 240 in the others, and
    `n_startup_trials` 10 per board in separate vs 30 in the joint runs.
- **Proposal streams are not paired across runs.** Each host session seeds its sampler with
  `sampler_seed + completed trials` (`nas/search.py:47-48`, `nas/run.py:628-630`). Every host restart
  therefore starts a new stream, and every run except separate_Pi restarted 1-3 times.
  - baseline1 and NoSkip agree only on trial 1: NoSkip restarted after trial 1.
  - baseline1 and random agree on 9 trials (1-5 and four more).
  - So no comparison below is a paired one.

## 1. Accounting (COMPLETE = Optuna told values; FAIL = told as failed)

| Run | RP2040 evals (feasible) | ESP32-S3 evals (feasible) | Pi 4 evals (feasible) | COMPLETE | infeasible | FAIL |
|---|---|---|---|---|---|---|
| baseline1 | 18 (0) | 117 (113) | 15 (14) | 147 | 20 | 3 |
| separate | 50 (0) | 50 (42) | 50 (50) | 140 | 48 | 10 |
| random | 53 (0) | 56 (49) | 41 (41) | 148 | 58 | 2 |
| NoSkip | 23 (0) | 106 (100) | 21 (21) | 150 | 29 | 0 |
| half_L | 17 (**2**) | 121 (121) | 12 (12) | 150 | 15 | 0 |

**Every FAIL is infrastructure; none comes from a model.**

| Run | FAILs | Causes |
|---|---|---|
| baseline1 | 3 | 2 Drive sync, 1 Pi governor |
| separate | 10 | 7 stuck esptool, 1 usbip re-attach, 2 Drive sync |
| random | 2 | see below |
| NoSkip | 0 | |
| half_L | 0 | |

random's two FAILs:
- **Trial 1:** the worker saw the pending row only near the host's timeout, and the host timed out
  mid-measurement.
- **Trial 40:** the worker wrote `ram_limit`, but Drive delivered it after the host's timeout.

Infeasible evaluations are almost all RP2040, from `ram_limit` and `latency_limit`. The ESP32-S3 had
2 to 6 `latency_limit` per L = 1 s run, and 0 in half_L.

## Q1. Joint vs separate (same 150 evaluations)

Plots: `q1_fronts.png`, `q1_hypervolume.png`, `q1_board_choice.png`; basis B.

- **Hypervolume:** joint 5,498 vs separate 5,441 on basis B (+1.0 %); 5,555 vs 5,494 on basis A
  (+1.1 %).
- **Best F1 per board:**

  | Board | joint | separate | Δ |
  |---|---|---|---|
  | ESP32-S3 | **0.7660** | 0.7377 | +0.028 |
  | Pi 4 | 0.7419 | **0.7691** | −0.027 |

  Both gaps are above the 0.02 tie rule, but **within the measured training noise** (90th percentile
  0.035), so neither is a real difference.
- **What is robust is where the budget went.** Joint put 117 evaluations on the ESP32-S3, 18 on the
  RP2040 and 15 on the Pi. Separate's fixed 50 / 50 / 50 spent 50 evaluations on the RP2040, where
  nothing was feasible in either run, and gave the Pi 3.3× joint's budget.
- **Anytime:** joint was at 5,493 (basis B) after 31 evaluations. Separate as run stays at 0 for 50
  evaluations because of block order; interleaved it reaches 5,254 by 50 and 5,441 by 100.

## Q2. TPE (baseline1) vs Random (random)

Plots: `q2_hypervolume.png` (y axis starts at 5,000), `q2_fronts.png`, `q2_board_choice.png`,
`q2_infeasible.png`; basis B.

- **Hypervolume:** TPE 5,498 vs Random 5,390 on basis B (+2.0 %); 5,555 vs 5,442 on basis A (+2.1 %).
  - Up to evaluation 30 both runs are random sampling (TPE's 30 start-up trials) and their curves
    cross.
  - TPE's lead appears at evaluation 31, its first model-guided proposal (F1 0.766, baseline1's best).
  - Random adds little after evaluation 66.
- **Infeasible spend:**

  | | TPE | Random |
  |---|---|---|
  | Infeasible evaluations, all 150 | 20 | 58 |
  | Infeasible evaluations after start-up (31-150) | 10 | 44 |
  | RP2040 evaluations after start-up (31-150) | 10 | 40 |

  Random kept proposing the RP2040 (53 in total, 52 infeasible); TPE, with the constraint model, nearly
  stopped (18 in total).
- **F1:**

  | | TPE | Random | Δ |
  |---|---|---|---|
  | Overall best | 0.7660 | 0.7604 | tie |
  | ESP32-S3 best | 0.7660 | 0.7350 | +0.031, within noise |
  | Pi 4 best | 0.7419 | 0.7604 | −0.0185, tie |

  Random gave the Pi 41 evaluations.
- **FAILs:** TPE 3, Random 2; neither run is affected materially.

## Q3. skip_training: baseline1 (on) vs NoSkip (off)

Plots: `q3_epochs.png`, `q3_fronts.png`; basis B.

- **What skip_training changes:** it only stops training a trial once its hardware verdict is
  infeasible. In both runs Optuna is told F1 0 + penalty energy for an infeasible trial, so the search
  signal is the same. Any result difference comes from the unpaired proposal streams (section 0) and
  training noise.
- **Results:**
  - Hypervolume: 5,584 (NoSkip) vs 5,498 (+1.6 %) on basis B.
  - Best F1: 0.7779 vs 0.7660 (Δ 0.012, a tie).
  - Fronts: both all ESP32-S3.

  **No evidence that skip_training changes the result.**
- **Cost, in epochs, which is independent of GPU speed:**

  | | baseline1 (skip on) | NoSkip (skip off) |
  |---|---|---|
  | Total epochs | 3,736 | 4,350 |
  | Epochs on non-valid trials | 393 (16 trainings stopped early) | 831 |

  skip_training saved about 440 epochs, roughly 10-12 % of a run's training: about 23 min at
  baseline1's GPU speed, or 54 min at NoSkip's.
- **Wall time is not comparable:** 11.4 h NoSkip vs 4.9 h baseline1 of active host time, but Colab ran
  at 7.4 vs 3.1 s/epoch, so the hours mostly measure the GPU session. The other runs were random at
  6.2 s/epoch and half_L at 1.9.
- **Training noise estimate** (the basis for the tie caveat throughout): 40 architectures were trained
  independently in two different L = 1 s runs (each run has its own `training_cache`; cache hits
  excluded).
  - |ΔF1| median 0.016, mean 0.017, 90th percentile 0.035, max 0.050.
  - 13 of 40 pairs are ≥ 0.02.

## Q4. Window length: baseline1 (L = 1 s) vs half_L (L = 0.5 s), S = 1 s

Plots: `q4_latency.png`, `q4_fronts_B.png` and `q4_fronts_A.png` (one per basis),
`q4_board_choice.png`.

**Latency**

| Board | log-mel window, L = 1 s → 0.5 s (ms) | median latency, feasible (ms) |
|---|---|---|
| ESP32-S3 | 64.7 → 32.7 | 192.9 → 122.4 |
| Pi 4 | 10.1 → 7.3 | 14.0 → 10.1 |
| RP2040 | 474.6 → 239.9 | (none feasible at L = 1 s) |

The ESP32-S3 inference median also falls, 128 → 90 ms: the input is 51 frames instead of 101, and
these are different architectures.

**Feasibility**

- ESP32-S3: 121 of 121 feasible (vs 113 of 117, with 2 `latency_limit`).
- RP2040: **2 feasible models, the first in any run.**
  - **Trial 86:** inference 715 ms + log-mel 240 ms = 955 ms. It is feasible only because of the
    shorter window: at L = 1 s it would need 1,190 ms. It is also one of three valid half_L rows that
    use the S − L overlap rule (inference > 500 ms).
  - **Trial 99:** inference 466 ms, 706 ms in total. It would meet the latency limit at L = 1 s
    (941 ms), but its activations scale with the frame count, so whether it would fit the RP2040's RAM
    at 101 frames is unknown.
  - Both are 64 mel, F1 0.641 and 0.700. Neither is on the overall front: the ESP32-S3 dominates it.

**F1**

- Best ESP32-S3 F1: 0.7566 vs 0.7660 (tie).
- Median feasible ESP32-S3 F1: 0.684 vs 0.692.
- Pi 4 best: 0.7566 vs 0.7419 (tie).
- No measurable F1 loss from the shorter context in this run. Note that the two runs train and
  validate on different crops (0.5 s vs 1 s), so this is a task-level comparison.

**Energy, ESP32-S3** (recomputed with the same model for both runs)

| Basis | median, L = 1 s → 0.5 s (mJ) | change | lowest, L = 1 s → 0.5 s (mJ) | change |
|---|---|---|---|---|
| B | 328 → 202 | −38 % | 321 → 179 | −44 % |
| A | 257 → 161 | −37 % | | |

- The saving comes from sleeping for S − L − t (about 0.38 s per period) instead of listening.
- It therefore depends on **P_sleep, which is unmeasured.** With the INA228 light-sleep reading taken
  over USB (167.5 mW, USB-JTAG alive, an upper bound) instead of the datasheet 16.3 mW:
  - the median is 264 mJ (−19 %);
  - the lowest is 249 mJ (−22 %).

  The direction holds; the size is uncertain by about 2×.
- **Pi 4:** about 2,807 vs 2,817 mJ, unchanged (idle-dominated).
- **Hypervolume** barely moves (B 5,538 vs 5,498; A 5,568 vs 5,555). With a 7,500 mJ reference, the
  area is dominated by the width to the reference point, so the about 140 mJ shift of the whole front
  hardly registers. Compare the fronts and medians, not the hypervolume.

**Board choice:** similar to baseline1 (ESP32-S3 121 vs 117, RP2040 17 vs 18, Pi 12 vs 15); mel 64 in
127 vs 124 trials.

## What we can and cannot claim

**Can claim** (robust to the single-run limits):

1. **The pipeline is reliable at this scale.** 900 evaluations in six runs passed every integrity
   check. All FAILs were infrastructure (Drive sync, USB, governor), and two runs had none.
2. **A constraint-aware TPE wastes far fewer evaluations on infeasible hardware than Random** (10 vs 44
   infeasible after start-up), and it ended with 2 % more hypervolume.
3. **Joint search allocates evaluations to the boards that produce feasible models.** Separate search
   spends a fixed third on the RP2040, where nothing was feasible at L = 1 s.
4. **skip_training saves about 10-12 % of training epochs**, with no sign of changing the search
   outcome.
5. **L = 0.5 s:**
   - halves the log-mel cost on every board;
   - makes RP2040 models feasible (2 found, one only possible at L = 0.5 s);
   - lowers ESP32-S3 energy per 1 s period by 19-44 %, depending on the sleep-power assumption;
   - shows no measurable F1 loss in this run.

**Cannot claim:**

1. **Any F1 ranking between designs.** All best-F1 gaps (0.009-0.031) are within the measured
   retraining noise (median 0.016, 90th percentile 0.035), and there is one run per design.
2. **Hypervolume differences of 1-2 % as significant.** With one seed each, and proposal streams reset
   at every host restart, a second run could reverse them.
3. **Wall-clock comparisons between runs.** Colab GPU speed varied 1.9-7.4 s/epoch, and host downtime
   differed.
4. **Absolute energy, or cross-board energy rankings, beyond the stated basis.** ESP32-S3 active/listen
   is measured; P_sleep (all boards), all RP2040 power and all Pi power are datasheet values.
5. **The size of half_L's energy saving**, until ESP32-S3 sleep power is measured off USB.
6. **That L = 0.5 s keeps F1 in general.** One run, and validation uses 0.5 s crops.

## Data sources

- `~/hil3_results/{baseline1,separate_final,separate_Pi,random,NoSkip,half_L}/`: `report.csv`,
  `config.txt`, `nas.log`, `optuna_history.json` (sha256-identical to the Drive folders; Drive read-only).
- Worker journals: `analysis_scripts/hil_worker/results/<run>/worker_journal.jsonl`.
- Host code `6cba574` (`analysis_scripts/hil_worker/results/crest_integration_6cba574/`):
  `measurement_outcome()` / `verify_outcome()` (policy v3), seeding in `nas/search.py`.
- Power: `analysis_scripts/energy/board_power.yaml` (datasheet), `board_power_measured.yaml` (INA228);
  log-mel windows: `preprocessing.yaml` (0.5 s measured 2026-12-06).
