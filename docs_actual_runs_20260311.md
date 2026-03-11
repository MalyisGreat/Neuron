# Actual Run Index (March 11, 2026)

This file indexes the code, synthetic artifacts, and real NWB benchmark outputs that were actually executed in this workspace and preserved in git.

## Test status

- `pytest -q`: `62 passed`

## Synthetic and smoke artifacts

- `bench_smoke.json`
- `bench_smoke.md`
- `bench_smoke_artifacts/`
- `review_benchmark.json`
- `review_benchmark.md`
- `review_benchmark_artifacts/`
- `tmp_report.json`
- `tmp_report_artifacts/`
- `upgraded_benchmark.json`
- `upgraded_benchmark.md`
- `upgraded_benchmark_artifacts/`
- `upgraded_benchmark_v2.json`
- `upgraded_benchmark_v2.md`
- `upgraded_benchmark_v2_artifacts/`

## Public-source scan

- Real-source scan bundle:
  - `runs/public_source_scan_real/20260310T230302Z/summary.json`
  - `runs/public_source_scan_real/20260310T230302Z/source_table.csv`

## Real NWB benchmark outputs

### Completed real runs

1. `sub-665691251`
   - Preset / scenario: `public_dandi_hard_cell`
   - Train sweeps: `[5, 10, 15]`
   - Hold-out sweeps: `[4]`
   - Top family: `rebound_spiker`
   - Train loss: `123.6189`
   - Hold-out loss: `69.4503`
   - Artifact root: `runs/long_benchmark/20260311T030446Z/cases/public_dandi_hard_cell/seed_0/`

2. `sub-643488707`
   - Preset: `training_presets/dandi_000570_sub-643488707_fast_probe.json`
   - Train sweeps: `[5, 8, 14]`
   - Hold-out sweeps: `[4]`
   - Top family: `delayed_rebound_burster`
   - Train loss: `128.9360`
   - Hold-out loss: `68.8538`
   - Artifact root: `runs/source_probes/dandi_000570_sub-643488707_fast_probe/20260311T042929Z/`

3. `sub-731978186`
   - Preset: `training_presets/dandi_000570_sub-731978186_fast_probe.json`
   - Train sweeps: `[4, 15, 21]`
   - Hold-out sweeps: `[14]`
   - Top family: `adapting_spiker`
   - Train loss: `279.3749`
   - Hold-out loss: `363.1528`
   - Artifact root: `runs/source_probes/dandi_000570_sub-731978186_fast_probe/20260311T041202Z/`

4. `sub-685740095`
   - Preset: `training_presets/dandi_000570_sub-685740095_fast_probe.json`
   - Train sweeps: `[4, 5, 23]`
   - Hold-out sweeps: `[17]`
   - Top family: `delayed_rebound_burster__pruned__ca_t_ka`
   - Train loss: `142.6137`
   - Hold-out loss: `444.2755`
   - Artifact root: `runs/source_probes/dandi_000570_sub-685740095_fast_probe/20260311T041826Z/`

### Partial real run

- `runs/long_benchmark/20260311T030446Z/`
  - This is a real-cell long benchmark run that timed out before the full five-cell panel completed.
  - It contains a complete result for `public_dandi_hard_cell` and partial logs for later scenarios.
  - Use it as partial evidence, not as a finished panel summary.

### Ad hoc low-budget panel summary

- `real_panel_probe.json`
  - This is a low-budget, ad hoc real-panel probe summary generated before the final panel wiring was finished.
  - Keep it as exploratory output, not as the primary benchmark record.
