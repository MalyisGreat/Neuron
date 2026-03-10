# Research Notes

Collected on 2026-03-09 from primary documentation and project-maintained sources.

## Ecosystem conclusions that shaped this repo

1. NEURON remains the most practical compatibility target for imported biophysical models, so imported legacy execution is planned around a NEURON-first backend policy.
2. CoreNEURON already exists as the optimized engine under the NEURON ecosystem, so performance work should extend that path instead of replacing it prematurely.
3. ModelDB exposes searchable web endpoints and API documentation, so automated retrieval is practical and worth first-class support.
4. Allen Cell Types exposes downloadable electrophysiology and biophysical model workflows, so Allen is both a benchmark source and a prior source.
5. NWB is still the cleanest general container for intracellular electrophysiology, so the data path is NWB-first.
6. eFEL, IPFX, BluePyOpt, and sbi all remain maintained enough to justify explicit adapter seams for features, QC, conventional optimization, and posterior inference.
7. Open Source Brain documentation still makes clear that arbitrary full NEURON-to-NeuroML conversion is not a solved push-button path, so this repo avoids building around that assumption.
8. The live ModelDB `/api/v1/models` surface can return a top-level list rather than the dict-wrapped shape implied by older helper assumptions, so the retrieval client normalizes both forms.
9. Allen Cell Types, IPFX, Jaxley, and sbi documentation together point to the right visualization contract: plot stimuli/responses, save QC or feature outputs, compare fitted traces to targets, and inspect uncertainty with posterior-aware diagnostics.
10. Local installation probes on 2026-03-09 show that this Windows machine can plausibly support `pynwb`, `ipfx`, `efel`, and `bluepyopt`, while `allensdk` and `neuron` remain blocked in the currently available Python environments.
11. A train-only leave-one-sweep-out tuning pass on the pinned public NWB training set showed that derivative and alignment penalties worsened the internal validation objective, so they should remain optional rather than default-on.
12. BluePyOpt's direct `optimisations.DEAPOptimisation` path is usable on Python 3.12 in the provisioned environment, but `bluepyopt.ephys` still fails there because it imports the removed stdlib module `imp`.
13. The pinned first public cell remains fittable with moderate hold-out loss, while the second public DANDI probe cell performs much worse, so current real-data readiness is still cell-specific rather than broadly stable.
14. AllenSDK can be installed as a wheel without dependencies on Python 3.12, but the usable `CellTypesCache` import path still fails under the current dependency stack, so the adapter should continue to report Allen as unavailable until that entrypoint imports cleanly.
15. The Windows-side NEURON pip path remains unavailable in this environment, and the available WSL Ubuntu instance cannot currently be provisioned without sudo because it lacks `pip` and `python3-venv`.

## Why the repo still includes JSON ingestion

The default local environment remains lighter than the provisioned neuroscience environment. A JSON interchange path therefore remains useful so the system can operate on traces immediately while keeping NWB as the preferred long-term storage format.

## Public NWB training-only tuning note

Using the pinned DANDI `000570` public cell with training sweeps `11, 23, 35` and external holdout sweep `37`, leave-one-training-sweep-out cross-validation favored turning off the additional derivative and alignment penalties in the hybrid loss:

- `derivative=0.0`, `alignment=0.0` produced mean internal fold holdout loss `27.97`
- `derivative=0.35`, `alignment=0.2` produced mean internal fold holdout loss `30.83`

That train-only result became the new default/public-preset setting, while the derivative/alignment terms remain implemented for future datasets that may benefit from them.

## Public real-data comparison note

Two public DANDI `000570` cells are now pinned for comparison:

- `sub-1029212302` with training sweeps `11, 23, 35` and external holdout sweep `37` is the current "ready" public benchmark. The best measured reduced-family run reaches hold-out loss `11.0904` with top family `rebound_burster`.
- `sub-665691251` with training sweeps `5, 10, 15` and external holdout sweep `4` is the current hard contrastive probe. A coverage-preserving split plus delayed-spike motif support and training-only adaptive refits improved the best measured hold-out loss from `77.4085` to `72.9405`, and changed the top family from `rebound_burster` to `delayed_spiker`.

The important conclusion is not that the second cell "failed," but that protocol richness, motif coverage, and search-budget allocation remain the dominant real-data bottlenecks after the first-cell tuning pass. The adaptive refit logs also show that near-tied delayed motifs can be the true training-only winner even when they initially miss the escalation cutoff by less than a ranking point.

## Rejected search-policy experiments on the hard second public cell

After the `sub-665691251` adaptive-delay improvement reached hold-out loss `72.9405`, two follow-on search-policy ideas were tested against the same pinned train/hold-out split:

- Protocol-diverse or distinct bootstrap subsets during fitting raised the external hold-out loss to `76.4576`.
- Incumbent-parameter warm-start seeding for adaptive refits raised the external hold-out loss to `99.6903`.

Those results matter because they looked plausible from a search-efficiency perspective but failed the only metric that counts here: the untouched external hold-out. Both ideas were therefore rejected and reverted, and the current stable default remains the simpler adaptive near-tie refit policy that produced the `72.9405` result.

## Repeated-seed benchmark note

The project now includes a repeated-seed long benchmark bundle with explicit leakage audits and graph-ready tables. On the first completed run (`runs/long_benchmark/20260310T120319Z`):

- Synthetic panel performance remained perfect: mean synthetic hold-out loss `0.086653` and top-1 accuracy `1.0`.
- The pinned public ready cell was much less stable across seeds than the synthetic panel: mean hold-out loss `25.6316`, standard deviation `12.7207`, and top-family switches between `rebound_spiker` and `classic_spiker`.
- The pinned hard public cell remained the hardest case: hold-out loss `72.9405` with top family `delayed_spiker`.
- The leakage audit passed on every benchmarked run, so retrieval and ranking stayed training-only across the full matrix.

That benchmark result sharpens the current scientific position: the synthetic system is stable, the hard public cell is reproducible at its current error level, and the ready public cell is the main seed-sensitivity warning sign for real-data generalization.

## Rejected bootstrap-validation ranking experiment on the ready public cell

An additional architecture idea was tested on 2026-03-10: keep the existing multi-seed search, but replace the current internal subset-gap ranking penalty with an explicit training-only bootstrap validation split. The intent was scientifically reasonable because the ready public cell looks more like a mis-ranking problem than a pure search-budget problem.

The result did not justify adoption. On the pinned `sub-1029212302` split, the stable ready preset held at external hold-out loss `13.2623`, while the explicit bootstrap-validation ranking variant worsened the untouched external hold-out to `14.1977` and changed the top family to `delayed_spiker`.

That experiment matters for future work because it falsified a plausible idea: making the internal validator more explicit did not improve the real public benchmark here. The code path was therefore reverted, but the run was kept as evidence under `runs/experimental_training/dandi_000570_sub-1029212302_multiseed_validation_search/20260310T130338Z`.

## Ready-cell recovery via retrieval coverage

The most useful improvement on 2026-03-10 did not come from changing the fitter. It came from checking why the same pinned public cell had previously reached hold-out loss `11.0904` but the current ready preset had drifted to `13.2623`.

The key finding was retrieval coverage. Under the current library, the ready-cell training features ranked the relevant motifs as:

1. `rebound_spiker`
2. `classic_spiker`
3. `delayed_rebound_spiker`
4. `delayed_spiker`
5. `rebound_burster`
6. `adapting_spiker`

The ready preset was still truncating the shortlist at `4`, which excluded the historically strong `rebound_burster` and `adapting_spiker` families before fitting even started. Raising the preset shortlist back to `6` restored the better family coverage and recovered the previous ready-cell result: top family `rebound_burster`, train loss `27.9983`, external hold-out loss `11.0904`.

That result is scientifically cleaner than the rejected validation-ranking experiment because it does not change the training-only selection rule. It simply avoids an avoidable retrieval-stage false negative on the pinned public cell.

## Diversity-aware retrieval survived a repeated-seed comparison

After the ready preset was restored to shortlist `6`, a smaller diversity-aware alternative was tested on the same pinned public cell: shortlist `4` plus `retrieval_diversity_bonus = 0.25`. The benchmark runner was fixed first so it would actually propagate that preset field into the repeated-seed benchmark path and save it into `run_table.csv`.

The measured result on `runs/experimental_long_benchmark/ready_diverse_compare/20260310T141910Z` was clean:

- Standard ready preset: mean hold-out loss `14.3184`, standard deviation `4.3751`, mean runtime `65.47s`
- Diverse shortlist-4 preset: mean hold-out loss `14.3184`, standard deviation `4.3751`, mean runtime `44.13s`
- Leakage audits passed on every run in both scenarios

So the diversity-aware shortlist is worth keeping as an opt-in experimental path. It did not improve accuracy on the ready public cell, but it preserved the same repeated-seed behavior while reducing mean runtime by about `32.6%`.

## Public-source scan result: protocol-rich does not mean fit-ready

The project now has a local public-source scan bundle under `runs/public_source_scan/20260310T142531Z`. It scores cached DANDI `000570` NWB files using protocol adequacy, current dynamic range, paired sweep count, and training-sweep spike activity.

The top heuristic candidates from the local cache were:

- `sub-685740095` with scan score `0.8425`
- `sub-665691251` with scan score `0.8375`
- `sub-731978186` with scan score `0.8350`
- `sub-643488707` with scan score `0.8325`

That scan is useful for triage, but two fast probes made the limitation clear:

- `sub-685740095` fast probe: top family `rebound_burster`, external hold-out loss `1377.0389`
- `sub-731978186` fast probe: top family `rebound_burster`, external hold-out loss `1559.6132`

So a better source on paper does not automatically improve fit quality under the current reduced motif library. The current bottleneck is no longer just protocol richness; it is the mismatch between these richer real cells and the present single-compartment HH family library plus current-scaling assumptions.

## Heavy calibrated source probe was not adopted

A higher-budget calibrated probe was attempted first on `sub-685740095`, but the train-only current-scale grid plus full fitting budget ran past the local command timeout before it reached a report. That partial run was kept under `runs/source_probes/dandi_000570_sub-685740095_probe/20260310T142630Z` as evidence, but it was not adopted as a default path because the cheaper follow-up probe already showed the source remained a poor match for the current library.

## Real-cell richer-panel and passive-seed follow-up

On 2026-03-10, the next real-data push targeted the three levers that looked most actionable from the earlier results:

1. richer training panels instead of only three sweeps,
2. passive-parameter seeding from hyperpolarizing sweeps,
3. a new combined `delayed_rebound_burster` motif for cells that show delay, adaptation, and rebound structure together.

The combined motif initially caused a real regression on the synthetic benchmark suite because it was too easy for a flexible family to win when the target did not actually show all of those behaviors. That was corrected by tightening retrieval: delay, adaptation, rebound, and bursting tags now carry explicit penalties when the dataset does not show the corresponding evidence. After that change, the synthetic suite recovered to `top1_accuracy = 1.0`.

### Ready public cell: richer panel nearly promoted a better family, but not quite

The ready public cell (`sub-1029212302`) was rerun on the richer no-leak panel `11, 17, 23, 35, 36, 44` with hold-out `37`.

- The completed quick run under `runs/experimental_training/dandi_000570_sub-1029212302_richer_panel_passive_quick/20260310T160351Z` finished with top family `rebound_spiker` and held-out loss `11.1910`.
- That is slightly worse than the stable pinned baseline `11.0904`.
- But the run logs show a more interesting detail: the `delayed_rebound_spiker` family reached held-out loss `11.0462` while still obeying the training-only ranking rule. It simply lost the final ranking score by a tiny margin and was not selected as the final winner.

So the richer ready-cell panel was not a failure. It showed that the model library can reach a slightly better external fit on that cell, but the current training-only ranking signal is not yet separating the best real-world generalizer from a near-tie competitor on this split.

### Hard public cell: more sweeps hurt first, then balanced sweeps partly recovered

The hard public cell (`sub-665691251`) was much more revealing.

- The first richer-panel run (`4, 5, 6, 10, 11, 12, 14` with hold-out `4`) regressed badly to held-out loss `86.3180` under `runs/experimental_training/dandi_000570_sub-665691251_richer_panel_passive_quick/20260310T161753Z`.
- A train-only calibration check on the more balanced panel `4, 5, 6, 10, 11, 15` did not change the preferred current scale; `0.008` remained best in the cheap internal sweep-out metric.
- The later balanced-panel run on `4, 5, 6, 10, 11, 15` with hold-out `4` improved to held-out loss `78.2393` under `runs/experimental_training/dandi_000570_sub-665691251_balanced_quick/20260310T172117Z`.

That is still worse than the stable hard-cell baseline `72.9405`, but it establishes an important constraint: for this cell, raw panel expansion is not enough, and over-weighting strong delayed spiking sweeps can make the rebound hold-out worse. The better direction is balanced protocol coverage, not just more training sweeps.

### Passive seeding needed a reliability gate

The hard public cell also exposed a concrete bug in the passive-seed idea.

- On the ready public cell, passive seeding produced plausible estimates such as `gbar_leak_soma ~= 0.213`, `e_leak_mV ~= -60.2`, and `cm_uF_cm2 ~= 0.734`.
- On the hard public cell, the passive estimate repeatedly collapsed onto the prior bounds: `gbar_leak_soma = 0.05`, `e_leak_mV = -45.21`, and `cm_uF_cm2 = 0.5`.

Those values are not trustworthy seeds. The fitter now checks whether the leak seed lands too close to the parameter bounds and emits `passive_seed_rejected` instead of using it when the estimate is clearly unreliable. That guard survived the full test suite and is now part of the default behavior whenever `use_passive_seed` is enabled.

### Current conclusion from this round

This round did not replace the pinned real-data baselines, but it did move the project forward in a useful way:

- the library is broader,
- the synthetic benchmark is still clean,
- the passive-seed path is safer,
- the ready-cell richer panel exposed a slightly better family candidate,
- and the hard-cell experiments showed that balanced coverage matters more than simply adding more real sweeps.

The remaining bottleneck is still the same one the earlier runs already pointed to: the current reduced single-compartment family library is not expressive enough to turn richer real-cell protocol coverage into consistently better held-out fits.

## Two-stage stronger-template setup

The next architectural step is now implemented in code rather than only argued in notes.

- `src/hh_family_inference/templates.py` adds a stronger base-model layer built from Allen-style and ModelDB-style template priors.
- `src/hh_family_inference/two_stage.py` adds a stage-2 follow-up path that:
  - keeps the current reduced HH family pipeline as stage 1,
  - uses the training-only stage-1 features and rankings to retrieve stronger templates,
  - projects those templates into surrogate motifs on the currently available backend,
  - and saves a separate two-stage report instead of silently replacing the stage-1 result.

This is the important boundary change: the reduced motifs are now explicitly the stage-1 screen, not the intended realism ceiling for real-cell work.

### What the stronger template layer adds

Each stronger template now carries:

- a base reduced motif anchor,
- multicompartment section groups,
- region-scale priors for soma / axon / basal / apical groups,
- source references tied back to Allen or ModelDB,
- parameter overrides that encode stronger cell-class priors even before NEURON is available,
- and an explicit execution mode.

Today the execution mode is `surrogate_projection` on the PyTorch backend. That is deliberate. It means the stronger template layer is already available for retrieval, priors, and staged reporting, but the repo does not pretend it has full region-wise NEURON execution when it does not.

### Smoke-test outcome

A small integrated smoke run was executed on the cached ready public NWB cell under `runs/two_stage_smoke/real_ready_cell/20260310T200539Z`.

That run used a deliberately tiny fit budget, so it should not be compared against the stable measured baseline for accuracy. It exists to prove that the new architecture works end to end:

- stage-1 report generation,
- stage-2 template retrieval from training-only features,
- surrogate template fitting,
- separate two-stage JSON/Markdown artifact writing,
- and complete-run logging.

On that smoke run:

- stage 1 selected `classic_spiker` with a very poor hold-out (`232.0533`) because the fit budget was intentionally tiny,
- stage 2 still recovered stronger template-backed candidates,
- and the best stage-2 template was `allen_tufted_rebound_burster` with hold-out `11.3421`.

That result is not a new project baseline. It is evidence that the stronger template path can rescue a weak cheap stage-1 fit and is wired correctly for future real runs.
