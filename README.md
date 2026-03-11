# HH Family Inference

`hh_family_inference` is a self-contained research scaffold for the scientifically honest version of conductance fitting:

given injected current and voltage recordings, return a ranked, uncertainty-aware family of Hodgkin-Huxley style models that fit the observed sweeps and generalize to held-out protocols.

## What Is Implemented

- A Python-centered internal representation for morphology, section groups, mechanisms, priors, protocols, and recordings
- A numerically stronger single-compartment HH reference backend in PyTorch with exponential gate updates and predictor-corrector voltage integration
- Curated motif retrieval before fitting
- Hybrid fitting loss over waveform, spike timing, e-features, subthreshold behavior, sparsity, and external held-out evaluation
- Ensemble-based uncertainty summaries and weak-constraint flags
- Repeat-safe per-sweep identities so repeated protocols are not silently collapsed during fitting or reporting
- An Allen-inspired internal spike/feature extractor that remains usable when IPFX/eFEL are unavailable
- Protocol adequacy assessment, scientific caveats, and confidence scoring
- Ranked improvement priorities that state what matters most next and why
- Optional pruning-and-refit of low-evidence channels
- Synthetic tier-1 and tier-2 benchmarks
- JSON dataset ingestion for immediate local use without the optional neuroscience stack
- Unit-aware NWB ingestion with current-clamp filtering, representative sweep selection, and optional downsampling/current rescaling
- Guarded passive-parameter seeding from hyperpolarizing sweeps, with automatic rejection when the estimate collapses onto prior bounds
- Training-only retrieval and family selection so the pinned external holdout is not leaked into model ranking
- Markdown report generation for human-readable handoff artifacts
- Runtime diagnostics, dependency inspection, and external-source CLI utilities
- Automatic figure bundles plus the raw trace/feature/uncertainty data needed to regenerate them
- Public-source scan tooling that ranks local NWB candidates and saves graph-ready CSV/JSON plus summary figures
- A stronger template-backed stage-2 real-cell path that follows the reduced-model screen with Allen/ModelDB-style priors and saves separate two-stage reports
- Optional adapter layers for DANDI, NEURON, Jaxley, NWB, Allen Cell Types, ModelDB, eFEL, IPFX, BluePyOpt, and SBI
- A direct BluePyOpt DEAP baseline path that uses the project backend/loss without relying on `bluepyopt.ephys`

## What Is Not Claimed

- This project does not claim true biological channel discovery from one voltage trace.
- It does not auto-convert arbitrary ModelDB code into every simulator.
- It does not treat a single best-fit parameter vector as sufficient scientific output.

## Quick Start

Create the benchmark report:

```bash
cd hh_family_inference
python run_benchmark.py --benchmark tonic_spiker --output tonic_report.json --markdown-output tonic_report.md
```

When `--output` or `--markdown-output` is used, a sibling artifact bundle is also saved automatically. You can choose the location explicitly with `--artifacts-dir`.

Provision a dedicated complete-run environment:

```bash
python scripts/setup_complete_env.py --attempt-everything --run-smoke-test
```

Run the full workflow into a timestamped output directory:

```bash
python run_complete_workflow.py --modeldb-query pyramidal
```

Enable the measured BluePyOpt baseline during a complete run:

```bash
python run_complete_workflow.py --run-bluepyopt-baseline --bluepyopt-generations 4 --bluepyopt-offspring-size 8
```

Run the full workflow on a public DANDI NWB file:

```bash
python run_complete_workflow.py --dandi-dandiset 000570 --dandi-version 0.230706.1630 --nwb-max-sweeps 4 --nwb-downsample-factor 10 --nwb-current-scale 0.02
```

Run the prepared public training preset with a fixed train/test split:

```bash
python run_training_preset.py --preset training_presets\\dandi_000570_sub-1029212302_ready.json
```

Run the same pinned public split with the stronger two-stage template follow-up enabled:

```bash
python run_training_preset.py --preset training_presets\\dandi_000570_sub-1029212302_two_stage_ready.json
```

Run the same pinned public split with the measured BluePyOpt baseline enabled:

```bash
python run_training_preset.py --preset training_presets\\dandi_000570_sub-1029212302_bluepyopt_baseline.json
```

Run the autotuned public training preset with train-only current-scale calibration:

```bash
python run_training_preset.py --preset training_presets\\dandi_000570_sub-1029212302_autotune.json
```

Run the second public-cell probe used to test cross-cell family stability:

```bash
python run_training_preset.py --preset training_presets\\dandi_000570_sub-665691251_probe.json
```

Run the harder second public-cell preset with training-only adaptive delayed-family refits:

```bash
python run_training_preset.py --preset training_presets\\dandi_000570_sub-665691251_adaptive_delay.json
```

Run the repeated-seed long benchmark with leakage audits and graph-ready outputs:

```bash
python run_long_benchmark.py
```

Scan the local DANDI cache and rank public NWB sources before spending time on heavier fitting runs:

```bash
python run_public_source_scan.py
```

Scan the local DANDI cache and export the top real candidates into reusable training presets:

```bash
python run_public_source_scan.py --export-presets-dir training_presets --export-top-k 4
```

Run the newer public-cell probes promoted from the source scan:

```bash
python run_training_preset.py --preset training_presets\\dandi_000570_sub-643488707_fast_probe.json
python run_training_preset.py --preset training_presets\\dandi_000570_sub-685740095_fast_probe.json
python run_training_preset.py --preset training_presets\\dandi_000570_sub-731978186_fast_probe.json
```

Run the real-cell benchmark panel only:

```bash
python run_long_benchmark.py --skip-bluepyopt-baseline --real-seed 0 --scenario public_dandi_scan_refresh_cell --scenario public_dandi_hard_cell --scenario public_dandi_top_scan_cell --scenario public_dandi_fast_spiker_cell --scenario public_dandi_balanced_spiker_cell
```

Run a harder benchmark with more optimization:

```bash
python run_benchmark.py --input-json examples/example_dataset.json --output local_report.json --markdown-output local_report.md
```

Inspect an NWB file and see which current-clamp sweeps the loader will use:

```bash
python run_benchmark.py --inspect-nwb path\\to\\recording.nwb
```

Run directly on a local NWB file:

```bash
python run_benchmark.py --input-nwb path\\to\\recording.nwb --nwb-max-sweeps 4 --nwb-downsample-factor 10 --nwb-auto-holdout-count 1
```

Write an example dataset schema:

```bash
python run_benchmark.py --write-example-json example_template.json
```

Inspect the current environment and optional dependency surface:

```bash
python run_benchmark.py --doctor
```

Build a small ModelDB retrieval manifest from the live API:

```bash
python run_benchmark.py --modeldb-query pyramidal --modeldb-limit 3 --output modeldb_manifest.json
```

Emit an Allen Cell Types fetch manifest:

```bash
python run_benchmark.py --allen-specimen-id 464198958 --allen-model-id 497232312
```

Inspect a downloaded NEURON or ModelDB bundle before trying to run it:

```bash
python run_benchmark.py --inspect-neuron-bundle path\\to\\bundle --output neuron_bundle.json
```

Run the test suite:

```bash
cd hh_family_inference
python -m pytest tests
```

Running `python benchmark_metrics.py` now also saves `benchmarks/benchmark_summary.png` alongside the latest metrics JSON.

## Layout

- `architecture.md`: canonical architecture plan for this subproject
- `src/hh_family_inference/`: package code
- `tests/`: benchmark and integration tests
- `examples/example_dataset.json`: minimal local data schema example
- `docs_task_breakdown.md`: explicit breakdown of completed and remaining work
- `docs_data_schema.md`: JSON dataset contract
- `docs_graph_requirements.md`: required figures, raw artifact contract, and rationale
- `docs_complete_run.md`: end-to-end environment setup and full workflow instructions
- `docs_long_benchmark.md`: repeated-seed benchmark matrix, leakage audit contract, and graph-ready output bundle
- `docs_public_data_sources.md`: official public-source options plus the local DANDI scan and probe outcomes
- `src/hh_family_inference/templates.py`: stronger template library with Allen/ModelDB-style priors and surrogate projections
- `src/hh_family_inference/two_stage.py`: stage-2 template follow-up path for realistic real-cell fitting
- `research_artifacts/`: saved train-only tuning and other empirical decision artifacts
- `training_presets/`: fixed real-data train/test split presets for reproducible runs
- `benchmarks/long_benchmark_metric_policy.json`: regression policy for long-benchmark flat metrics

## Current Measured Real-Data Status

- Pinned public cell `sub-1029212302`: best measured reduced-family run reaches hold-out loss `11.0904` with top family `rebound_burster`.
- Hard public probe cell `sub-665691251`: best measured stable run reaches hold-out loss `72.9405` with top family `delayed_spiker` under the training-only adaptive-delay preset.
- Ready-cell richer-panel experiments did not beat the stable pinned baseline overall, but the stronger delayed-rebound family reached an intermediate held-out loss of `11.0462` before losing the final training-only rank by a narrow margin; the completed quick run finished at `11.1910`.
- Hard-cell panel balance matters more than raw sweep count: the overstuffed richer-panel run regressed to `86.3180`, while the later balanced-panel run recovered to `78.2393`, still above the stable `72.9405` reference.
- Passive seeding helped on the ready public cell but produced bound-clipped estimates on the hard cell; the fitter now rejects those seeds automatically instead of letting them bias the search.
- Experimental diverse-shortlist ready-cell path: repeated-seed benchmarking preserved the same mean hold-out loss (`14.3184`) and standard deviation (`4.3751`) as the shortlist-6 ready preset, while reducing mean runtime from `65.47s` to `44.13s`.
- Source-rich public cells do not automatically fit well under the current reduced library: fast probes on `sub-685740095` and `sub-731978186` produced hold-out losses of `1377.0389` and `1559.6132`.
- More aggressive search-policy variants were tested on the hard probe and rejected: protocol-diverse bootstrap subsets and incumbent warm-start adaptive refits both worsened the pinned external hold-out and were not kept as defaults.
- The repeated-seed long benchmark now saves raw run tables, family tables, leakage audits, flat metrics, and summary figures so later graphing does not depend on re-parsing ad hoc logs.
- The new two-stage real-cell scaffold keeps the current reduced-model path as stage 1 and then fits stronger template-backed surrogates in stage 2; a small end-to-end real-data smoke run is saved under `runs/two_stage_smoke/real_ready_cell/20260310T200539Z`.

## Research Position

- Internal Python IR is the stable product boundary.
- The current reduced HH family library is now the stage-1 retrieval screen, not the intended final realism ceiling for real-cell work.
- NEURON is the preferred import and execution backend for existing ModelDB and Allen models.
- Stronger templates are encoded now with region groups and source priors, but they still project onto the reduced backend when NEURON is unavailable.
- Jaxley or another differentiable backend is an optional reduced-model path, not the default path for arbitrary legacy imports.
- NWB is the preferred recording container.
- JSON remains a practical fallback container in this repo because the default local environment is intentionally lighter than the provisioned neuroscience environment.
- The provisioned `.venv312-complete` environment now has `pynwb`, `ipfx`, `efel`, `bluepyopt`, and `sbi`; `neuron` and a usable AllenSDK CellTypes path remain blocked on the currently available Windows Python stack.
- Runtime diagnostics are part of the product boundary so operator decisions are grounded in actual dependency and hardware state.
- Retrieval narrows the search space before fitting.
- Retrieval and family ranking use training sweeps only; held-out sweeps are reserved for external evaluation and reporting.
- The output is a ranked family with uncertainty, not a single supposedly true mechanism list.
