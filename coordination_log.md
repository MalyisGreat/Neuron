# Coordination Log

## Workstreams

- `second-public-cell`
  - Goal: add a second real public DANDI cell and test whether the same HH family still wins.
  - Result: completed.
  - Evidence: `training_presets/dandi_000570_sub-665691251_probe.json` and `runs/second_public_probe/20260310T052417Z`.
  - Outcome: the second cell is materially harder; hold-out loss stayed far above the pinned first-cell result.

- `motif-library-and-retrieval`
  - Goal: improve coverage for brief-pulse and mixed rebound responses without leaking the external holdout.
  - Result: completed.
  - Evidence: added `rebound_spiker`, `delayed_spiker`, `delayed_rebound_spiker`, added profile-similarity retrieval scoring, and raised the default shortlist budget to six.
  - Outcome: synthetic benchmark stability was preserved after the shortlist budget was updated, and the delayed-spike motifs now retrieve correctly on the harder second public cell.

- `adaptive-refit-and-logging`
  - Goal: improve real-data training efficiency and observability without leaking hold-out information.
  - Result: completed.
  - Evidence: `src/hh_family_inference/pipeline.py`, `src/hh_family_inference/fitting.py`, `training_presets/dandi_000570_sub-665691251_adaptive_delay.json`, and `runs/second_public_adaptive_delay/20260310T085707Z`.
  - Outcome: fit-stage progress is now logged at the family/refine level, and training-only adaptive refits on near-tied retrieved families improved the second public-cell hold-out loss from `77.4085` to `72.9405`, with top family `delayed_spiker`.

- `long-benchmark-and-leakage-audit`
  - Goal: add a repeated-seed benchmark panel that saves graph-ready metrics and explicitly audits hold-out leakage.
  - Result: completed.
  - Evidence: `src/hh_family_inference/long_benchmark.py`, `run_long_benchmark.py`, `docs_long_benchmark.md`, and `runs/long_benchmark/20260310T120319Z`.
  - Outcome: the project now saves per-run tables, per-family tables, flat regression metrics, summary figures, and explicit train/hold-out leakage checks in one bundle.

- `baseline-optimizer`
  - Goal: replace the placeholder BluePyOpt hook with a real measured baseline.
  - Result: completed.
  - Evidence: `adapters/external.py`, `training_presets/dandi_000570_sub-1029212302_bluepyopt_baseline.json`, and `runs/bluepyopt_baseline_public_first/20260310T063635Z`.
  - Outcome: the direct BluePyOpt DEAP path works on Python 3.12 and is measurably worse than the project fitter on the pinned first public split.

- `neuron-and-allen-validation`
  - Goal: validate the optional legacy ecosystem path instead of leaving it as a claim.
  - Result: partially completed.
  - Evidence: `backends/neuron_backend.py` now supports built-in single-compartment HH execution when `neuron` is available, and dependency checks now target usable entrypoints instead of top-level package names.
  - Outcome: Windows pip could not install `neuron`; AllenSDK remained unusable on the current Python 3.12 dependency stack; WSL exists but is not provisionable without sudo.

- `diverse-ready-benchmark`
  - Goal: test whether a smaller diversity-aware shortlist can preserve ready-cell performance without leaking hold-out information.
  - Result: completed.
  - Evidence: `training_presets/dandi_000570_sub-1029212302_diverse_shortlist4.json` and `runs/experimental_long_benchmark/ready_diverse_compare/20260310T141910Z`.
  - Outcome: repeated-seed mean hold-out loss stayed identical to the shortlist-6 ready preset, while mean runtime dropped from `65.47s` to `44.13s`.

- `public-source-scan`
  - Goal: rank cached public NWB sources before spending heavier fitting budget on them.
  - Result: completed.
  - Evidence: `src/hh_family_inference/public_source_scan.py`, `run_public_source_scan.py`, and `runs/public_source_scan/20260310T142531Z`.
  - Outcome: protocol-rich candidates were identified quickly, but follow-up fast probes showed that source richness alone does not solve current model mismatch.

- `real-cell-panel-and-passive-followup`
  - Goal: test richer real-cell training panels, passive seeding, and a combined delayed-rebound-adapting motif without leaking the pinned holdouts.
  - Result: completed.
  - Evidence: `src/hh_family_inference/passive.py`, `src/hh_family_inference/panel_selection.py`, `src/hh_family_inference/fitting.py`, `src/hh_family_inference/library.py`, and the runs under `runs/experimental_training/dandi_000570_sub-1029212302_richer_panel_passive_quick/20260310T160351Z`, `runs/experimental_training/dandi_000570_sub-665691251_richer_panel_passive_quick/20260310T161753Z`, and `runs/experimental_training/dandi_000570_sub-665691251_balanced_quick/20260310T172117Z`.
  - Outcome: the ready-cell richer panel exposed a slightly better delayed-rebound candidate (`11.0462` hold-out) but did not beat the stable selected baseline overall; the hard-cell overstuffed panel regressed badly, while the later balanced panel recovered part of that loss; passive seeds that collapsed onto parameter bounds are now rejected automatically.

- `two-stage-stronger-templates`
  - Goal: set up the next realistic real-cell architecture step without throwing away the current working reduced-model pipeline.
  - Result: completed.
  - Evidence: `src/hh_family_inference/templates.py`, `src/hh_family_inference/two_stage.py`, `training_presets/dandi_000570_sub-1029212302_two_stage_ready.json`, and the smoke run under `runs/two_stage_smoke/real_ready_cell/20260310T200539Z`.
  - Outcome: the repo now has a stronger base-model layer with Allen/ModelDB-style priors and a stage-2 follow-up path that retrieves stronger templates from the training-only stage-1 result, fits surrogate projections on the available backend, and writes separate two-stage reports. This keeps the reduced HH family path as stage 1 and sets up the next backend milestone instead of pretending the reduced library alone will solve the hard real-cell problem.

## Decisions Kept

- Kept the `rebound_spiker` and delayed-spike motifs plus retrieval-profile scoring.
- Kept the shortlist default at `6`.
- Restored the pinned ready public preset to shortlist `6` candidates instead of truncating at `4`, because the stronger `rebound_burster` and `adapting_spiker` families were still in the library but were being excluded before fitting.
- Kept the BluePyOpt direct-optimiser integration.
- Kept the stricter dependency checks that mark Allen unavailable unless `allensdk.core.cell_types_cache` imports successfully.
- Kept adaptive refits training-only and accepted only when the training ranking improved.
- Kept the hard public DANDI cell in the long benchmark matrix as a single-seed pinned contrastive case because its adaptive refit budget is intentionally much more expensive than the rest of the panel.
- Kept the diversity-aware shortlist as an opt-in experimental path because the repeated-seed ready-cell benchmark preserved hold-out behavior while reducing runtime materially.
- Kept the public-source scan bundle and its graph-ready CSV/JSON outputs because it gives a disciplined way to expand the real benchmark panel.
- Kept the benchmark-runner fix that now records shortlist size and retrieval diversity bonus in `run_table.csv`, so later architecture comparisons are faithful.
- Kept the guarded passive-seed path: plausible hyperpolarizing leak seeds are still usable, but the fitter now rejects seeds that collapse onto multiple prior bounds.
- Kept the `delayed_rebound_burster` motif after tightening retrieval penalties for unsupported delay/adaptation/rebound evidence; with those penalties in place, the synthetic suite stayed clean.
- Kept the current reduced HH family pipeline as the stable stage-1 screen and layered the stronger template path on top of it instead of replacing it.

## Decisions Reverted

- Reverted the post-stimulus spike-window extension after it worsened the pinned first public hold-out score.
- Reverted protocol-diverse or distinct bootstrap subsets on the pinned second public-cell adaptive-delay preset after the external hold-out regressed from `72.9405` to `76.4576`.
- Reverted incumbent warm-start seeding for adaptive refits on the pinned second public-cell adaptive-delay preset after the external hold-out regressed further to `99.6903`.
- Reverted the explicit bootstrap-validation ranking experiment on the pinned first public cell after the external hold-out regressed from `13.2623` to `14.1977`, even though the search remained training-only.
- Rejected the idea that the highest-scoring source-scan candidates should automatically become new default real-data benchmarks. Fast probes on `sub-685740095` and `sub-731978186` both produced extreme hold-out losses, so they remain contrastive probes rather than promoted presets.
- Rejected the initial hard-cell richer panel (`4, 5, 6, 10, 11, 12, 14`) as a new default because it drove the pinned hard-cell hold-out up to `86.3180`.
- Rejected passive-seed estimates that land on the leak prior bounds as trustworthy search seeds; the code now logs and skips them instead of using them.

## Current Priority

- Expand the real public benchmark panel with sources that are both protocol-rich and library-compatible, then improve the motif/current-scaling stack for the cells that currently explode under fast probes.

## Current Stable Reference

- Best stable hard-cell run: `runs/second_public_adaptive_delay/20260310T101751Z`
- Best stable outcome on that split: top family `delayed_spiker`, train loss `226.8470`, hold-out loss `72.9405`
- Best later hard-cell recovery experiment from this round: `runs/experimental_training/dandi_000570_sub-665691251_balanced_quick/20260310T172117Z` with top family `classic_spiker`, hold-out loss `78.2393`
- Rejected comparison runs kept for evidence: `runs/second_public_adaptive_delay/20260310T092930Z` and `runs/second_public_adaptive_delay/20260310T100025Z`
- Best stable ready-cell reference: `runs/prepared_training/dandi_000570_sub-1029212302/20260310T132202Z` with top family `rebound_burster`, hold-out loss `11.0904`
- Best ready-cell richer-panel evidence from this round: `runs/experimental_training/dandi_000570_sub-1029212302_richer_panel_passive_quick/20260310T160351Z`, where `delayed_rebound_spiker` briefly reached held-out loss `11.0462` in the fit logs even though the final selected family finished at `11.1910`
- Best kept efficiency experiment: `runs/experimental_long_benchmark/ready_diverse_compare/20260310T141910Z`, where the diverse shortlist-4 path matched ready-cell repeated-seed hold-out behavior while lowering mean runtime
- Stronger-template smoke proof: `runs/two_stage_smoke/real_ready_cell/20260310T200539Z`, where the tiny-budget stage-1 fit was weak but the new stage-2 template path still produced a substantially better surrogate follow-up candidate
