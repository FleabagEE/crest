# HIL NAS runs, December 2026: what the eight runs show

Runs (150 hardware evaluations each; one run per configuration, except joint TPE, which has two seeds):

| Run | Design | Differs from baseline1 in |
|---|---|---|
| baseline1 | joint, TPE (MOTPE), L = 1 s, S = 1 s, skip_training on | (reference) |
| separate | 3 independent TPE studies, 50 per board (Pi segment = separate_Pi) | hw_selection; 10 start-up trials per board |
| random | joint, Random sampler | sampler |
| NoSkip | joint, TPE, skip_training off | skip_training |
| half_L | joint, TPE, L = 0.5 s, S = 1 s | L_s (and the 0.5 s feature cache) |
| baseline2 | joint, TPE (MOTPE), seed 43 | sampler seed (a replicate of baseline1) |
| NSGA2 | joint, NSGA-II (population 30), seed 42 | sampler; one manual restart (section 0) |

Files: `summary_tables.md` (every generated table), `trials.csv` (one row per trial; `run`, `design`,
`segment`, `eval_index`, v3 outcome, Optuna state, FAIL cause, written energy and both recomputed
energies), `q1_*`…`q5_*.png`, and `compare_runs.py`, which regenerates everything. It is read-only on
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
same architecture trained in two runs differs by a median of 0.016, with a 90th percentile of 0.037 and
a maximum of 0.050 (69 pairs). So any F1 gap below about 0.037 is within what retraining alone
produces. (Side note: the first six run folders alone gave 40 pairs with a 90th percentile of 0.035.)

## 0. Integrity and settings (all eight runs pass)

- **Report integrity:**
  - every report has contiguous trial numbers, no duplicate (trial, attempt), every row `finalized`, and
    no `pending` rows;
  - `latency_ms` = log-mel + inference on every measured row;
  - the host's own `verify_outcome()` (`6cba574`, policy v3) accepts every row;
  - no stray `report*`/`tmp*` files in the Drive folders, except a `report.gsheet` in `separate/` (a
    Google Sheets file someone opened, not a protocol file).
- **Re-dispatches** (`restart_count` = 1, a host restart re-sent the trial's hardware request,
  `nas/run.py:358`): random 9, 81; NoSkip 1, 55, 103; half_L 137; baseline2 39, 42, 122; NSGA2 66,
  125. In the two new runs each re-measured the same model; the repeats agree within 0.4 % in latency,
  and the host used the later attempt.
- **Backups:** all eight folders have `report.csv`, `config.txt`, `nas.log` and
  `optuna_history.json`, byte-identical (sha256) to the Drive run folders.
- **NSGA2 is read from `NSGA2/rollback/`.** After the run finished, the top-level `report.csv` and
  `optuna_history.json` in its Drive folder were cut back to trials 1-82. Per the host author, this was
  an accidental "run all" in the notebook that also executed the rollback cell. `rollback/` holds the
  complete 150-trial report and history and the trial 83+ files (with `rollback_manifest.json`), which
  is why we read from there. The 82-trial files are an exact prefix of the 150-trial ones.
- **NSGA2 had one manual restart from trial 82.** Trials 83-86 failed on the ESP32-S3 (the worker saw
  no new rows for 31 minutes), the study was interrupted and restarted from 82 finalized trials, and
  those four FAILs were removed: they are not in its report or history. NSGA-II then proposed different
  architectures for trials 83 onward.
- **Settings** (every `Study host=` line and every `config.txt`):
  - the same everywhere: epochs 55, patience 10, monitor `val_accuracy`, mel_bins [64, 128],
    TensorFlow 2.15.1, energy reference 7,500 mJ, policy v3; sampler seed 42 except baseline2 (43);
  - the intended differences: sampler Random (random) and NSGA-II with population 30 (NSGA2),
    `skip_training` false (NoSkip), L_s 0.5 (half_L, with its own 0.5 s feature fingerprints),
    `hw_selection` separate (separate), seed 43 (baseline2);
  - also different: `measurement_timeout_s` 180 in baseline1, 240 in separate/random/NoSkip/half_L,
    300 in baseline2 and NSGA2; `n_startup_trials` 10 in separate (per board) and NSGA2 vs 30 in the
    joint TPE runs. For NSGA2 the 10 has no effect, per the host author: NSGA-II uses
    `population_size` = 30, and its start-up is that first generation of 30. Host commit `4f485a9`
    for NSGA2 vs `6cba574` for every other run.
- **Proposal streams are not paired across runs.** Each host session seeds its sampler with
  `sampler_seed + completed trials` (`nas/search.py:47-48`, `nas/run.py:628-630`). Every host restart
  therefore starts a new stream, and every run except separate_Pi restarted 1-6 times.
  - baseline1 and NoSkip propose the same model on 2 of 150 trials (1 and 31); NoSkip restarted after
    trial 1, so the match at trial 31 is a coincidence, not pairing.
  - baseline1 and random agree on 9 trials (1-5 and four more); baseline1 and NSGA2 on 16 (1-10 and
    six more).
  - So no comparison below is a paired one.

## 1. Accounting (COMPLETE = Optuna told values; FAIL = told as failed)

| Run | RP2040 evals (feasible) | ESP32-S3 evals (feasible) | Pi 4 evals (feasible) | COMPLETE | infeasible | FAIL |
|---|---|---|---|---|---|---|
| baseline1 | 18 (0) | 117 (113) | 15 (14) | 147 | 20 | 3 |
| separate | 50 (0) | 50 (42) | 50 (50) | 140 | 48 | 10 |
| random | 53 (0) | 56 (49) | 41 (41) | 148 | 58 | 2 |
| NoSkip | 23 (0) | 106 (100) | 21 (21) | 150 | 29 | 0 |
| half_L | 17 (**2**) | 121 (121) | 12 (12) | 150 | 15 | 0 |
| baseline2 | 28 (0) | 92 (90) | 30 (30) | 149 | 29 | 1 |
| NSGA2 | 14 (0) | 95 (91) | 41 (41) | 149 | 17 | 1 |

**Every FAIL is infrastructure; none comes from a model.**

| Run | FAILs | Causes |
|---|---|---|
| baseline1 | 3 | 2 Drive sync, 1 Pi governor |
| separate | 10 | 7 stuck esptool, 1 usbip re-attach, 2 Drive sync |
| random | 2 | see below |
| NoSkip | 0 | |
| half_L | 0 | |
| baseline2 | 1 | 1 Drive sync (trial 28) |
| NSGA2 | 1 | 1 Drive sync (trial 15); the 4 removed by the manual restart are not counted |

random's two FAILs:
- **Trial 1:** the worker saw the pending row only near the host's timeout, and the host timed out
  mid-measurement.
- **Trial 40:** the worker wrote `ram_limit`, but Drive delivered it after the host's timeout.

Infeasible evaluations are almost all RP2040, from `ram_limit` and `latency_limit`. The ESP32-S3 had
1 to 6 `latency_limit` per L = 1 s run, and 0 in half_L.

## Q1. Joint vs separate (same 150 evaluations)

Plots: `q1_fronts.png`, `q1_hypervolume.png`, `q1_board_choice.png`; basis B. Joint has two seeds
(baseline1, seed 42; baseline2, seed 43); **separate was run with one seed (42) only.**

- **Hypervolume:**

  | | joint seed 42 | joint seed 43 | separate seed 42 |
  |---|---|---|---|
  | Basis B | 5,498 (+1.0 %) | 5,549 (+2.0 %) | 5,441 |
  | Basis A | 5,555 (+1.1 %) | 5,604 (+2.0 %) | 5,494 |

  The two joint seeds differ from each other by about as much (0.9 %) as seed 42 differs from separate.
- **Best F1 per board:**

  | Board | joint seed 42 | joint seed 43 | separate | Δ (seed 42 / 43) |
  |---|---|---|---|---|
  | ESP32-S3 | 0.7660 | **0.7739** | 0.7377 | +0.028 / +0.036 |
  | Pi 4 | 0.7419 | **0.7739** | 0.7691 | −0.027 / +0.005 (tie) |

  All gaps are **within the measured training noise** (90th percentile 0.037, max 0.050), so none is a
  real difference. The Pi gap even changes sign between the two joint seeds.
- **Where the budget went:**

  | | RP2040 | ESP32-S3 | Pi 4 |
  |---|---|---|---|
  | joint seed 42 | 18 | 117 | 15 |
  | joint seed 43 | 28 | 92 | 30 |
  | separate seed 42 | 50 | 50 | 50 |

  The split varies a lot between the two joint seeds (the Pi doubled, the ESP32-S3 fell by a fifth),
  but in both the joint search spent far fewer evaluations on the RP2040, where nothing was feasible
  in any L = 1 s run, than separate's fixed 50.
- **Anytime:** joint seed 42 was at 5,493 (basis B) after 31 evaluations; seed 43 at 5,257 by 50 and
  5,549 by 100. Separate as run stays at 0 for 50 evaluations because of block order; interleaved it
  reaches 5,254 by 50 and 5,441 by 100.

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
  6.2 s/epoch, half_L at 1.9, baseline2 at 4.8 and NSGA2 at 5.8.
- **Training noise estimate** (the basis for the tie caveat throughout): 69 pairs of the same
  architecture trained independently in two different L = 1 s runs (each run has its own
  `training_cache`; cache hits excluded).
  - |ΔF1| median 0.016, mean 0.017, 90th percentile 0.037, max 0.050.
  - 25 of 69 pairs are ≥ 0.02.
  - Side note: before baseline2 and NSGA2 were added, 40 pairs gave median 0.016, 90th percentile
    0.035, max 0.050.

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

## Q5. Sampler: MOTPE (baseline1) vs NSGA-II (NSGA2), same seed 42

Plots: `q5_hypervolume.png` (y axis starts at 5,000), `q5_fronts.png`, `q5_board_choice.png`,
`q5_infeasible.png`; basis B.

Start-up is 30 random trials for both: MOTPE's `n_startup_trials` 30, and NSGA-II's first generation
(population 30). "After start-up" is evaluations 31-150. The two runs propose the same architecture for
16 trials, including 1-10; their F1s still differ (independent training).

- **Infeasible spend:**

  | | MOTPE | NSGA-II |
  |---|---|---|
  | Infeasible evaluations, all 150 | 20 | 17 |
  | Infeasible evaluations after start-up (31-150) | 10 | 9 |
  | RP2040 evaluations after start-up (31-150) | 10 | 7 |
  | FAIL | 3 | 1 (+4 removed by the manual restart) |

  Both avoid the RP2040 about equally well after start-up.
- **Board choice** (RP2040 / ESP32-S3 / Pi 4): MOTPE 18 / 117 / 15, NSGA-II 14 / 95 / 41. NSGA-II kept
  a steady share on the Pi 4; MOTPE concentrated on the ESP32-S3.
- **Hypervolume:** MOTPE 5,498 vs NSGA-II 5,403 on basis B (−1.7 %); 5,555 vs 5,458 on basis A
  (−1.8 %). MOTPE was already ahead during start-up (5,286 vs 5,093 after 10 evaluations) and added
  its largest step at evaluation 31, its first guided proposal.
- **Fronts:** MOTPE 9 points, all ESP32-S3; NSGA-II 3 points (2 ESP32-S3, 1 Pi 4). The lowest energy
  is about the same (321 vs 323 mJ, basis B).
- **F1:** best 0.7660 (MOTPE, ESP32-S3) vs 0.7545 (NSGA-II, Pi 4), a tie (Δ 0.012). ESP32-S3 best
  0.7660 vs 0.7495 (Δ 0.017, tie); Pi 4 best 0.7419 vs 0.7545 (tie).

**Same caution as Q1/Q2:** one seed per sampler. The F1 gaps are within training noise (median 0.016,
90th percentile 0.037, max 0.050). The 1.7 % hypervolume gap is less than twice the 0.9 % gap
between the two joint TPE seeds, so it is not claimable either. NSGA2 also ran different host code
(`4f485a9`) and had a manual restart that removed four failed trials.

## What we can and cannot claim

**Can claim** (robust to the single-run limits):

1. **The pipeline is reliable at this scale.** 1,100 hardware evaluations in eight run folders (1,050
   in the seven compared designs) passed every integrity check. All FAILs were infrastructure (Drive
   sync, USB, governor), and two runs had none. (Not counted: the four NSGA2 trials removed by its
   manual restart, also infrastructure.)
2. **A constraint-aware TPE wastes far fewer evaluations on infeasible hardware than Random** (10 vs 44
   infeasible after start-up), and it ended with 2 % more hypervolume.
3. **Joint search allocates evaluations to the boards that produce feasible models.** Separate search
   spends a fixed third on the RP2040, where nothing was feasible at L = 1 s. The board split varies a
   lot between seeds 42 and 43 (ESP32-S3 117 vs 92, Pi 4 15 vs 30, RP2040 18 vs 28), but the joint
   search spent fewer evaluations on the RP2040 than separate's 50 in both.
4. **skip_training saves about 10-12 % of training epochs**, with no sign of changing the search
   outcome.
5. **L = 0.5 s:**
   - halves the log-mel cost on every board;
   - makes RP2040 models feasible (2 found, one only possible at L = 0.5 s);
   - lowers ESP32-S3 energy per 1 s period by 19-44 %, depending on the sleep-power assumption;
   - shows no measurable F1 loss in this run.

**Cannot claim:**

1. **Any F1 ranking between designs.** All best-F1 gaps (0.005-0.036) are within the measured
   retraining noise (median 0.016, 90th percentile 0.037, max 0.050), and every design except joint
   TPE has one run.
2. **Hypervolume differences of 1-2 % as significant.** The two joint TPE seeds already differ by
   0.9 %, and proposal streams reset at every host restart, so a second run could reverse any of them.
   This includes MOTPE vs NSGA-II (−1.7 %, one seed each).
3. **A sampler ranking between MOTPE and NSGA-II.** One seed each; NSGA2 ran newer host code and had a
   manual restart.
4. **Wall-clock comparisons between runs.** Colab GPU speed varied 1.9-7.4 s/epoch, and host downtime
   differed.
5. **Absolute energy, or cross-board energy rankings, beyond the stated basis.** ESP32-S3 active/listen
   is measured; P_sleep (all boards), all RP2040 power and all Pi power are datasheet values.
6. **The size of half_L's energy saving**, until ESP32-S3 sleep power is measured off USB.
7. **That L = 0.5 s keeps F1 in general.** One run, and validation uses 0.5 s crops.

## Data sources

- `~/hil3_results/{baseline1,separate_final,separate_Pi,random,NoSkip,half_L,baseline2}/` and
  `~/hil3_results/NSGA2/rollback/`: `report.csv`, `config.txt`, `nas.log`, `optuna_history.json`
  (sha256-identical to the Drive folders; Drive read-only).
- Worker journals: `analysis_scripts/hil_worker/results/<run>/worker_journal.jsonl`.
- Host code `6cba574` (`analysis_scripts/hil_worker/results/crest_integration_6cba574/`):
  `measurement_outcome()` / `verify_outcome()` (policy v3), seeding in `nas/search.py`. NSGA2 ran host
  `4f485a9`, which is not in this repo; its rows are checked with the `6cba574` rules and all pass.
- Power: `analysis_scripts/energy/board_power.yaml` (datasheet), `board_power_measured.yaml` (INA228);
  log-mel windows: `preprocessing.yaml` (0.5 s measured 2026-12-06).
