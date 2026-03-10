# Complete Run

This project now has two operator entrypoints for a full run:

1. Environment provisioning
   - `python scripts/setup_complete_env.py`
   - Default target: a dedicated Python 3.12 virtual environment at `.venv312-complete`
   - Output: `.setup/complete_env/setup_report.json` and `.setup/complete_env/setup_report.md`
2. End-to-end workflow execution
   - `python run_complete_workflow.py`
   - Output: `runs/complete/<timestamp>/...`

## What The Complete Workflow Saves

- `doctor.json`: runtime environment and dependency surface
- `verification/`: optional test run logs
- `templates/example_dataset.json`: example local input contract
- `reports/<dataset>/report.json`
- `reports/<dataset>/report.md`
- `reports/<dataset>/artifacts/`: figures plus raw trace, feature, ranking, and uncertainty data
- `benchmarks/latest-metrics.json`
- `benchmarks/benchmark_summary.png`
- `manifests/`: optional DANDI, NWB inspection, ModelDB, Allen, and NEURON bundle metadata
- `summary.json`
- `summary.md`

## Current Platform Reality

On this machine:

- Python 3.13 is good for the core pipeline, plotting, JSON, NWB, IPFX, eFEL, and BluePyOpt.
- Python 3.12 is the better target for a broader optional stack and is the default for environment provisioning.
- `allensdk` and `neuron` may still fail on this Windows setup; the setup report captures that explicitly instead of hiding it.

## Typical Commands

Provision the complete environment:

```bash
python scripts/setup_complete_env.py --attempt-everything --run-smoke-test
```

Run the full synthetic suite plus manifests:

```bash
python run_complete_workflow.py --modeldb-query pyramidal
```

Run the full workflow on a local dataset:

```bash
python run_complete_workflow.py --input-json examples/example_dataset.json
```

Run the full workflow on a public DANDI NWB file:

```bash
python run_complete_workflow.py --dandi-dandiset 000570 --dandi-version 0.230706.1630 --nwb-max-sweeps 4 --nwb-downsample-factor 10 --nwb-current-scale 0.02
```

Run the prepared public training preset with a fixed test set:

```bash
python run_training_preset.py --preset training_presets\\dandi_000570_sub-1029212302_ready.json
```

Inspect or run a local NWB file through the lighter operator surface:

```bash
python run_benchmark.py --inspect-nwb path\\to\\recording.nwb
python run_benchmark.py --input-nwb path\\to\\recording.nwb --nwb-max-sweeps 4 --nwb-downsample-factor 10 --nwb-auto-holdout-count 1
```

## Prepared Public Split

The current ready-to-run public preset is:

- `training_presets/dandi_000570_sub-1029212302_ready.json`
- `training_presets/dandi_000570_sub-1029212302_autotune.json`

The fixed ready preset pins:

- DANDI dandiset `000570`, version `0.230706.1630`
- asset path `sub-1029212302/sub-1029212302_ses-1030953959_icephys.nwb`
- training sweeps `11`, `23`, `35`
- hold-out test sweep `37`
- `nwb_downsample_factor = 10`
- `nwb_current_scale = 0.012`
- fit budget `population_size = 8`, `refine_starts = 3`, `coordinate_rounds = 1`

The autotune preset adds a train-only current-scale calibration pass over:

- `0.01`
- `0.011`
- `0.012`
- `0.013`
- `0.014`
- `0.015`

Every run now also writes `dataset_split.json` next to each report so the exact train/test boundary is preserved with the training artifacts.

Attempt the posterior stack during provisioning:

```bash
python scripts/setup_complete_env.py --include-posterior
```
