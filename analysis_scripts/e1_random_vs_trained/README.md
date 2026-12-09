# E1: random-weight (dummy) vs trained models

E1 checks that the HIL worker can measure a model with random weights in place of the trained one:
both versions of the same architecture are benchmarked on every board, and their latency and RAM are
compared.

- `run_e1.py`: runs the benchmark (needs the boards). Results are in `results/`; `results/e1_summary.md`
  is the summary table.
- `make_e1_figure.py` → `e1_random_vs_trained.png`: random vs trained weights, (a) inference latency and
  (b) peak RAM, log-log with a y = x line.
- `make_e1_difference.py` → `e1_difference.png`: the slide version, (trained − random) / random × 100 %
  per trial, grouped by board (16:9, 300 dpi).

## Data source

Both figure scripts read the committed results from **commit `1d4c8ac`** (2026-12-03, the first commit
with the RP2040 data) with `git show` / `git ls-tree`. They need no checkout and no hardware, and they
re-measure nothing.

- Latency: the median of the 10 timed runs per board, trial and variant in
  `results/e1_per_run_samples.csv`.
- RAM: the worker's `peak_ram_bytes` from the result JSONs. On the MCUs this is static RAM including the
  used tensor arena; on the Pi 4 it is the LiteRT runner's peak RSS growth. When two result files
  measure the same trial, the newer one is used.
- Points: ESP32-S3 trials 001/002/004, Pi 4 001/002/004, RP2040 001/002. RP2040 trial 004 is left out
  because both versions are `ram_limit`, the same verdict.

Max |difference|: time 0.85 %, RAM 0.04 % (ESP32-S3, Pi 4); RP2040 0.21 % / 0.009 %.

## How to run

From the repository root, in the `crest` conda environment (only matplotlib is needed beyond the
standard library):

```
python analysis_scripts/e1_random_vs_trained/make_e1_figure.py
python analysis_scripts/e1_random_vs_trained/make_e1_difference.py
```

Both print their per-trial values and write the PNG next to the script. Options: `--commit REV` (default
`1d4c8ac`), `--repo PATH` (default: this repository) and `--out FILE`.
