# Long Benchmark

This project now has a repeated-seed benchmark path that is meant to answer three questions at once:

1. How stable is the ranking across seeds?
2. How well does the system generalize on pinned external holdouts?
3. Did any part of retrieval or ranking leak hold-out information?

## Command

```bash
python run_long_benchmark.py
```

The default matrix is:

- synthetic tonic spiker, adapting spiker, and rebound burster with repeated seeds
- the pinned public DANDI ready cell with repeated seeds
- the pinned hard public DANDI cell as a single-seed contrastive case because its adaptive refit budget is intentionally much more expensive

## Output contract

Each run writes a timestamped folder under `runs/long_benchmark/` with:

- `summary.md` and `summary.json`: high-level benchmark result summary
- `run_table.csv`: one row per scenario/seed with top family, losses, confidence, runtime, split, and leakage status
- `run_table.csv` also records shortlist size, retrieval diversity bonus, and adaptive-refit budget so architecture experiments can be graphed without re-reading preset files
- `family_table.csv`: ranked-family rows for later graphing
- `raw_runs.jsonl` and `family_records.jsonl`: append-friendly raw records
- `scenario_summaries.json`: per-scenario mean, spread, modal top family, and leakage pass rate
- `overall_summary.json`: synthetic, real, runtime, and leakage rollups
- `flat_metrics.json`: flat numeric metrics for regression history and trend charts
- `leakage_audit.json`: explicit pass/fail checks for train/holdout disjointness and training-only selection
- `figures/`: summary figures generated from the saved tables
- `cases/<scenario>/seed_<n>/`: full per-run report, split manifest, source manifest, and artifact bundle

## Leakage checks

Every run audits these conditions:

- selection scope is `training_only`
- train and hold-out protocol ids are disjoint
- selection protocol ids are a subset of the training protocol ids
- selection protocol ids exclude all hold-out protocol ids
- split counts match the dataset sweep count
- an external hold-out is present
- the report's hold-out flag agrees with the saved split manifest
- when train-only current-scale calibration is active, calibration training sweeps stay disjoint from calibration hold-out sweeps

If any of those checks fails, the run is marked as leaking and the failed checks are saved in `leakage_audit.json`.

## Trend tracking

`flat_metrics.json` is designed to be consumed by the regression-explainability workflow. The local metric policy file is:

- `benchmarks/long_benchmark_metric_policy.json`

Use it with the regression history script to preserve a time series of:

- synthetic top-1 accuracy
- synthetic and real mean hold-out loss
- leakage pass rate
- key public-cell hold-out losses
- total pipeline runtime

## Architecture-comparison note

The benchmark runner now preserves preset-level retrieval settings, including `retrieval_diversity_bonus`. That matters for experimental runs such as `runs/experimental_long_benchmark/ready_diverse_compare/20260310T141910Z`, where the ready public cell was benchmarked under:

- the stable shortlist-6 preset
- the diversity-aware shortlist-4 preset

That run showed identical repeated-seed hold-out behavior but materially lower runtime for the diverse shortlist, and the saved `run_table.csv` captures those configuration fields directly.
