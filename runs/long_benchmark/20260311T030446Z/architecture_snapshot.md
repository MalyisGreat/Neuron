# Project

- Name: HH Family Inference
- Date started: 2026-03-09
- Owner: Josh / Codex
- Status: active
- Scope: A Python-centered research system that ingests intracellular current-clamp recordings, retrieves plausible HH-style motifs, fits uncertainty-aware model families, and evaluates them on held-out protocols before any claim is made about channel necessity.

## Vision and Context

- Problem statement: Build a conductance-inference workflow that is scientifically honest about partial identifiability and operationally useful for benchmarking, model retrieval, and family-level uncertainty reporting.
- In-scope:
  - Internal model IR for morphology, section groups, mechanisms, priors, stimuli, and recordings
  - Synthetic tier-1 and tier-2 benchmarks
  - A working reduced-model reference backend in Python/PyTorch
  - Retrieval before fitting
  - Hybrid losses spanning waveform, features, spike timing, subthreshold behavior, sparsity, and external held-out reporting
  - Ensemble-based uncertainty summaries and weak-constraint flags
  - Optional adapters for NWB, Allen Cell Types, ModelDB, NEURON, Jaxley, eFEL, IPFX, BluePyOpt, and SBI
- Out-of-scope:
  - Day-one multicompartment whole-cell fitting at Allen or ModelDB scale
  - Full free-form channel discovery without priors
  - Automatic arbitrary NEURON to NeuroML mechanism conversion
  - Strong biological claims from a single protocol or trace
- Primary assumptions:
  - Fixed or lightly perturbed kinetics are much more tractable than free kinetics plus free channel selection.
  - The best initial output is a ranked family of candidate models, not a single point estimate.
  - Protocol design and held-out evaluation matter as much as optimizer choice.
  - A Python IR with backend adapters is more durable than building the system directly around HOC.
- Constraints:
  - The default local environment remains light, while the provisioned `.venv312-complete` environment now carries `pynwb`, `ipfx`, `efel`, `bluepyopt`, and `sbi`.
  - NEURON and AllenSDK still do not have a clean validated path in the currently available Windows Python environments.
  - The first serious version must still run today, so optional integrations must degrade gracefully.
  - This repo already hosts an unrelated Qwen tracing project, so the new work must remain isolated in its own folder.

## Architecture Overview

- Components and boundaries:
  - `ir.py`: canonical representation of models, parameters, protocols, recordings, and ranked outputs
  - `backends/torch_hh.py`: differentiable reduced-model execution backend for the MVP
  - `library.py` and `retrieval.py`: curated motif library plus feature-conditioned shortlist retrieval
  - `features.py`: built-in feature extraction and optional eFEL/IPFX bridges
  - `losses.py` and `fitting.py`: hybrid scoring, multistart fitting, and empirical posterior family construction
  - `assessment.py`: protocol adequacy and family-support analysis
  - `benchmarks.py`: synthetic benchmarks and held-out protocols
  - `adapters/`: NWB, Allen, ModelDB, NEURON, and external-inference adapters
  - `adapters/external.py`: direct BluePyOpt baseline execution plus dependency-quality checks for optional ecosystems
  - `adapters/dandi.py`: public DANDI asset discovery and download for reproducible real-data runs
  - `diagnostics.py`: runtime environment and optional dependency inspection
  - `visualization.py`: figure generation plus raw artifact bundles for trace, feature, ranking, and uncertainty plots
  - `complete_run.py`: timestamped full-workflow orchestration for verification, reports, artifacts, and manifests
  - `reporting.py`: markdown report generation for scientific handoff
  - `pipeline.py` and `cli.py`: orchestration and operator-facing entrypoints
- Responsibility map:
  - IR owns invariants and serialization boundaries.
  - Retrieval narrows motifs before expensive fitting.
  - Backends only execute IR; they do not define the product semantics.
  - Fitting produces ensembles, pruning suggestions, and uncertainty summaries, not just a winner.
  - Evaluation is always protocol-aware and splits training from held-out sweeps.
- Data flow:
  - Current injection plus voltage recordings -> dataset QC -> built-in and optional external features -> training-only retrieval features -> motif shortlist -> multistart fitting per motif with train-only selection scores -> prune/refit optional channels -> external held-out evaluation -> ranked family report with uncertainty and caveats.
- External dependencies:
  - Required today: `numpy`, `torch`
  - Optional later: `pynwb`, `allensdk`, `neuron`, `jax`, `jaxley`, `efel`, `ipfx`, `bluepyopt`, `sbi`
  - Live remote surfaces already checked against current public docs: DANDI archive APIs, ModelDB API responses, Allen Cell Types docs, and NEURON/NMODL documentation

## Technical Design

- Language/framework stack: Python 3.13, NumPy, PyTorch
- Core interfaces:
  - `python -m hh_family_inference --benchmark tonic_spiker`
  - `FamilyInferencePipeline.run(dataset)`
  - `TorchHHBackend.simulate(model_ir, parameters, protocol)`
  - `ModelDBClient.search_models(...)`
  - `NWBAdapter.load_dataset(path)`
- Persistence/storage model:
  - JSON-serializable report dictionaries
  - Human-readable markdown reports
  - Optional JSON dataset interchange for local current-clamp files
  - Optional downstream artifact paths for NWB files, Allen downloads, and ModelDB bundles
  - No database is required for the MVP
- State and consistency model:
  - Datasets are immutable snapshots of protocol plus voltage recordings.
  - Fitting runs are deterministic with explicit seeds.
  - Ranked families retain posterior samples and weak-constraint flags rather than collapsing them away.
- Deployment topology:
  - Runs locally with the PyTorch backend today
  - Extends to NEURON/CoreNEURON or Jaxley when those packages are installed
  - Treats Allen and ModelDB as external data and model sources rather than hardcoded assets
- Non-functional requirements (availability, latency, scale, cost):
  - The benchmark path must run without lab infrastructure or proprietary data.
  - Missing optional dependencies must fail with actionable messages, not crashes deep in execution.
  - Held-out protocol scoring is mandatory for ranking.
  - Complexity penalties and uncertainty summaries must discourage over-interpretation.

## Decision Log

- Decision ID: ADR-001
- Date: 2026-03-09
- Owner: Codex
- Decision: Create this work as an isolated subproject folder instead of merging it into the top-level Qwen package.
- Rationale: The repo already hosts an unrelated product and coupling them would create packaging and maintenance confusion.
- Alternatives considered: Modify the root package; create ad hoc scripts without structure
- Risks: Discovery is slightly lower than a top-level package
- Status: active

- Decision ID: ADR-002
- Date: 2026-03-09
- Owner: Codex
- Decision: Use a Python IR plus backend adapters, with NEURON as the preferred legacy execution backend and a reduced PyTorch backend for the MVP.
- Rationale: This preserves ecosystem compatibility without making the whole system dependent on HOC or unavailable packages on day one.
- Alternatives considered: Build directly in HOC; target only a differentiable backend
- Risks: Two backends create translation overhead
- Status: active

- Decision ID: ADR-003
- Date: 2026-03-09
- Owner: Codex
- Decision: Fit fixed-kinetics conductance families first and expose uncertainty explicitly.
- Rationale: This matches the identifiability limits of current-clamp fitting and keeps the project scientifically credible.
- Alternatives considered: Free kinetics plus unrestricted channel discovery
- Risks: Some true biological variability is pushed into model mismatch rather than fitted parameters
- Status: active

- Decision ID: ADR-004
- Date: 2026-03-09
- Owner: Codex
- Decision: Make retrieval a first-class stage before optimization.
- Rationale: Searching over all possible channels and source models is a combinatorial trap; shortlist retrieval is the practical control point.
- Alternatives considered: Exhaustive subset search from day one
- Risks: Retrieval bias can hide a missing motif from the shortlist
- Status: active

- Decision ID: ADR-005
- Date: 2026-03-09
- Owner: Codex
- Decision: Rank candidate families with train-only selection scores, internal validation penalties, and complexity-aware losses; reserve the pinned holdout for final external evaluation only.
- Rationale: External holdouts are too important to leak into retrieval or family ranking, but train-only RMSE alone is still too easy to overfit.
- Alternatives considered: Direct held-out ranking; train-only RMSE; feature-only fitting
- Risks: Internal train-only validation can still be a noisy surrogate when few training sweeps are available
- Status: active

- Decision ID: ADR-006
- Date: 2026-03-09
- Owner: Codex
- Decision: Add explicit protocol-adequacy assessment and scientific caveat reporting to every run.
- Rationale: The user explicitly wanted scientifically honest inference, and protocol richness is central to identifiability.
- Alternatives considered: Keep protocol assessment implicit in documentation only
- Risks: The adequacy heuristic is still a proxy rather than a formal optimal-experimental-design calculation
- Status: active

- Decision ID: ADR-007
- Date: 2026-03-09
- Owner: Codex
- Decision: Add pruning-and-refit support for low-evidence optional channels.
- Rationale: The requested workflow included staged channel selection rather than a fixed always-on superset.
- Alternatives considered: Report low conductances without refitting a simpler family
- Risks: Heuristic pruning thresholds can be imperfect on borderline cases
- Status: active

- Decision ID: ADR-008
- Date: 2026-03-09
- Owner: Codex
- Decision: Expose diagnostics and external-source inspection directly in the CLI instead of leaving adapters as library-only hooks.
- Rationale: Integration work that cannot be exercised by operators is too easy to drift or remain untested.
- Alternatives considered: Keep examples in docs only; rely on ad hoc Python snippets
- Risks: The CLI surface grows and needs tests to stay coherent
- Status: active

- Decision ID: ADR-009
- Date: 2026-03-10
- Owner: Codex
- Decision: Treat public DANDI NWB assets as the default real-data proving ground and make NWB loading unit-aware, current-clamp-only, and subset-selectable.
- Rationale: Real intracellular NWB files often mix clamp modes and rely on NWB conversion metadata, so naive raw-array loading is not scientifically or operationally safe.
- Alternatives considered: Keep NWB support as a thin best-effort loader; rely on ad hoc manual downloads and preprocessing
- Risks: Automatic subset selection and current rescaling are heuristics that must remain explicit in reports
- Status: active

- Decision ID: ADR-010
- Date: 2026-03-10
- Owner: Codex
- Decision: Add fixed public training presets and save dataset split manifests alongside every run.
- Rationale: Real training without a persisted train/test boundary is not reproducible enough for later comparison or debugging.
- Alternatives considered: Rely on auto-selected holdouts only; keep split information implicit in logs
- Risks: Presets can go stale if the curated public test set changes
- Status: active

- Decision ID: ADR-011
- Date: 2026-03-10
- Owner: Codex
- Decision: Support optional train-only current-scale calibration for real NWB runs before final evaluation on the pinned holdout set.
- Rationale: The reduced HH backend uses abstract current drive, so a measured front-end current rescaling step improves real-data fidelity without contaminating the holdout with direct tuning.
- Alternatives considered: Keep a single hard-coded current scale; tune current scale on the holdout
- Risks: Calibration increases runtime and still remains a heuristic surrogate for a more principled biophysical unit-matching layer
- Status: active

- Decision ID: ADR-012
- Date: 2026-03-10
- Owner: Codex
- Decision: Keep derivative and alignment losses implemented, but disable them in the default public preset after train-only cross-validation on the pinned NWB training sweeps.
- Rationale: Leave-one-training-sweep-out tuning showed those extra terms worsened the train-only selection objective on the current public cell, so they should remain optional rather than silently forcing a worse default.
- Alternatives considered: Keep the new terms enabled by default; remove the terms entirely
- Risks: Another dataset may benefit from those terms, so the defaults may need to become dataset-conditional later
- Status: active

- Decision ID: ADR-013
- Date: 2026-03-10
- Owner: Codex
- Decision: Keep diversity-aware shortlist retrieval as an opt-in experimental path and preserve it only when repeated-seed benchmarking shows no hold-out regression.
- Rationale: The ready public cell needed better motif coverage without paying the full shortlist-six runtime tax, but any retrieval change must survive a leakage-audited repeated-seed comparison before it can be trusted.
- Alternatives considered: Raise the shortlist globally; keep the diversity logic out of the benchmark path
- Risks: A smaller diverse shortlist can still hide a motif on datasets whose behavior is not captured by the current priority tags
- Status: active

- Decision ID: ADR-014
- Date: 2026-03-10
- Owner: Codex
- Decision: Add a public-source scan bundle that ranks local NWB candidates by protocol richness before spending heavier fitting budget on them.
- Rationale: Real-data progress was bottlenecked by benchmark selection, and protocol-rich source discovery is cheaper than blindly probing large public cells one by one.
- Alternatives considered: Hand-pick future public cells from logs; probe every cached NWB asset directly
- Risks: Protocol-rich sources can still fit very poorly under the current reduced motif library, so scan scores must remain clearly heuristic
- Status: active

- Decision ID: ADR-015
- Date: 2026-03-10
- Owner: Codex
- Decision: Add a two-stage real-cell path in which the current reduced HH families remain the stage-1 retrieval screen and a stronger template-backed layer becomes stage 2.
- Rationale: The orchestration stack is already serviceable, but the reduced single-compartment family base is too weak for broader real-cell fitting. Stronger templates let the project introduce Allen/ModelDB-style priors and region groups now without blocking on full NEURON execution.
- Alternatives considered: Rewrite the project around NEURON immediately; keep tuning the reduced family library only
- Risks: Until NEURON or another richer backend is available, stage-2 execution is still a surrogate projection of the stronger template rather than full region-wise simulation
- Status: active

## Update Cadence

- Trigger: Any change in the IR, backends, fitting objectives, supported data sources, or scientific claims
- Review cadence: At the end of each implementation phase
- Who approves updates: Josh
- Last reviewed: 2026-03-10

## Open Risks and Issues

- The reduced-model backend currently targets single-compartment motifs. Impact: strong initial benchmark coverage, but not yet realistic dendritic inference. Mitigation: preserve region-level parameterization in the IR and add richer backends later. Owner: Codex. Due date: phase 6.
- Optional adapters still depend on packages that are not installed locally. Impact: manifests and inspection paths are runnable now, but full external execution remains unverified. Mitigation: keep the CLI inspection path explicit and run real NWB/Allen/NEURON cases as soon as those dependencies are added. Owner: Codex. Due date: next integration pass.
- The reduced HH library uses abstract current-drive scaling, while real NWB inputs arrive in physical current units. Impact: a backend-facing current scale factor may be needed for stable family ranking on real data. Mitigation: make any applied current rescaling explicit in the dataset metadata, logs, and reports. Owner: Codex. Due date: ongoing.
- The current public preset uses a curated single-cell train/test split rather than a broad benchmark panel. Impact: it is a reproducible smoke-test for real data, not yet a statistically broad external evaluation suite. Mitigation: add more curated public presets as new cells are validated. Owner: Codex. Due date: next real-data pass.
- The second public DANDI probe cell currently fits much worse than the pinned first public cell. Impact: family ranking and loss levels are not yet stable across real cells. Mitigation: preserve the second-cell preset as a contrastive benchmark and expand the motif library or protocols before claiming broader readiness. Owner: Codex. Due date: next real-data pass.
- Protocol-rich public cells can still produce extreme real-data loss under the current reduced motif library. Impact: source-quality heuristics are useful for triage but not enough to guarantee fit-readiness. Mitigation: keep source-scan rankings separate from fit results and add motif-library or backend upgrades before treating new source-rich cells as ready benchmarks. Owner: Codex. Due date: next real-data pass.
- The new stage-2 template layer currently projects stronger multicompartment priors onto the reduced backend when NEURON is unavailable. Impact: better priors are available now, but the full biological benefit of region-wise scales still depends on backend work. Mitigation: keep execution mode explicit in every two-stage report and connect the template layer to NEURON as the next backend milestone. Owner: Codex. Due date: next backend pass.
- Synthetic benchmarks are generated from the same channel library used for fitting. Impact: they validate orchestration and optimizer behavior more than cross-library realism. Mitigation: add Allen and curated ModelDB benchmarks next. Owner: Codex. Due date: phase 4.
- Sparse channel masking is approximated today through conductance shrinkage rather than a full discrete posterior over mechanism subsets. Impact: pruning decisions are useful but not final. Mitigation: connect the SBI and sparsity stages once optional dependencies are available. Owner: Codex. Due date: phase 5.
- The current protocol-adequacy analysis is heuristic. Impact: it surfaces real risk but does not replace formal experimental design. Mitigation: later add protocol-optimization utilities and richer identifiability diagnostics. Owner: Codex. Due date: phase 5.
- Windows-side optional dependency support is uneven. Impact: BluePyOpt direct optimisation works, but `bluepyopt.ephys`, AllenSDK CellTypesCache, and NEURON remain partially or fully blocked. Mitigation: keep dependency checks entrypoint-specific and validate Linux/WSL or alternate Python environments before claiming those backends are ready. Owner: Codex. Due date: ongoing.

## Change History

- 2026-03-09 | Created the architecture plan and isolated subproject structure | The repo needed a canonical design before implementation
- 2026-03-09 | Chose a Python IR with a working PyTorch reference backend and optional NEURON/Jaxley adapters | The local environment lacks the heavier neuroscience stack today
- 2026-03-09 | Added protocol adequacy analysis, pruning-and-refit, markdown reporting, and a JSON dataset fallback path | The second pass expanded the MVP into a more complete staged workflow
- 2026-03-09 | Added runtime diagnostics plus CLI-accessible ModelDB, Allen, and NEURON inspection paths | The integration boundary needed to be runnable and testable from the operator surface, not just from imported modules
- 2026-03-10 | Added unit-aware NWB inspection/loading plus a public DANDI download path for reproducible real-data runs | The real-data path needed to be executable and loggable without manual notebook preprocessing
- 2026-03-10 | Added fixed public training presets plus per-run dataset split manifests | The ready state needed a pinned train/test set and a one-command training surface
- 2026-03-10 | Added optional train-only current-scale calibration and tuned the public preset based on measured real-data improvement | The next practical accuracy gain was front-end current-drive calibration against the pinned training split
- 2026-03-10 | Moved retrieval and family ranking to training-only data, then re-tuned the hybrid loss with train-only cross-validation | The external holdout needed to stay clean while the loss and selection logic were pushed further
- 2026-03-10 | Expanded the motif library with a rebound-spiker variant and raised the default shortlist budget to four motifs | Retrieval needed room to consider the new library element without regressing the synthetic benchmark suite
- 2026-03-10 | Added ranked improvement opportunities, a direct BluePyOpt baseline path, and a second public-cell probe preset | The next-phase work needed measured evidence about real-data bottlenecks, baseline optimizer behavior, and cross-cell stability
- 2026-03-10 | Fixed the repeated-seed benchmark runner to preserve preset retrieval-diversity settings and save those config fields into graph-ready run tables | Architecture experiments needed faithful benchmark accounting before their runtime or accuracy deltas could be trusted
- 2026-03-10 | Added a local public-source scan bundle plus fast source probes for top-ranked DANDI candidates | Source selection needed to become measurable, and the scan/probe split made it clear that protocol richness alone does not solve current model mismatch
- 2026-03-10 | Added a stronger template-backed stage-2 path for real-cell fitting, including surrogate projections of Allen/ModelDB-style templates onto the current backend | The next realistic step needed a better model base without throwing away the working stage-1 pipeline
