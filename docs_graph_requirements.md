# Graph Requirements

This project should save figures that answer the scientific question it actually claims to solve:

given current injection and voltage recordings, return a ranked, uncertainty-aware family of HH-style models that reproduces the observed sweeps and generalizes to held-out protocols.

## Essential Per-run Graphs

1. `protocol_overview`
   - Why: protocol richness determines identifiability, so the stimulus family and held-out split must be visible.
   - Source basis: Allen Cell Types examples explicitly work by downloading and plotting stimuli and responses from NWB files, and IPFX quick-start outputs QC and sweep figures for current-clamp analysis.
2. `trace_overlays`
   - Why: the core product must show observed vs predicted voltage traces, not just scalar losses.
   - Source basis: Jaxley optimization examples center the fit around matching voltage traces.
3. `heldout_trace_overlays`
   - Why: the claim is about generalization to held-out protocols, so training-only overlays are insufficient.
   - Source basis: this is an inference from the project goal plus held-out evaluation practice in model fitting.
4. `residuals`
   - Why: structured error over time is easy to miss in a single overlay or aggregate loss.
   - Source basis: this is an inference from standard model-diagnostics practice.
5. `feature_comparison`
   - Why: e-features and spike-train features are part of the objective, so they need an explicit validation plot.
   - Source basis: eFEL extracts electrophysiology features from voltage/current traces, and IPFX outputs feature tables and QC results for intracellular sweeps.
6. `family_ranking`
   - Why: the output is a ranked family, not a single best model, so train vs held-out behavior across families must be visible.
   - Source basis: this is an inference from the family-ranking design of this repo.
7. `parameter_uncertainty`
   - Why: the system is uncertainty-aware, so posterior intervals must be shown directly.
   - Source basis: sbi diagnostics emphasize posterior inspection and posterior predictive checking rather than point estimates alone.
8. `channel_support`
   - Why: channel selection is staged and sparse, so retained vs weak vs pruned channels must be shown explicitly.
   - Source basis: this is an inference from the staged pruning workflow in this repo.

## Raw Data That Must Be Saved With The Graphs

1. Exact time, current, observed-voltage, and predicted-voltage arrays for each plotted sweep.
2. Per-sweep extracted features for the observed trace and each ranked family.
3. Family ranking metrics, train/held-out losses, and support scores.
4. Parameter bounds, best-fit values, posterior intervals, and posterior samples.
5. Protocol metadata including tags, duration, amplitude range, and hold-out status.

These are saved so every figure can be regenerated without rerunning inference.

## Later-stage Graphs

1. `posterior_pairplot`
   - Needed once a richer posterior stage such as `sbi` is active.
   - Source basis: sbi examples and diagnostics include pairplots and posterior predictive checks.
2. `simulation_based_calibration`
   - Needed for synthetic recovery benchmarks once the posterior stage is mature.
   - Source basis: sbi diagnostics include simulation-based calibration and TARP-style checks.
3. `benchmark_summary`
   - Needed across the synthetic suite to track fit quality, confidence, adequacy, and runtime over time.

## Source Links

- Allen Cell Types example docs: https://allensdk.readthedocs.io/en/latest/_static/examples/nb/cell_types.html
- IPFX quick-start: https://ipfx.readthedocs.io/en/latest/quick_start.html
- eFEL docs: https://bluebrain.github.io/eFEL/
- Jaxley optimization example: https://jaxleyverse.github.io/jaxley/tutorials/11_ion_differences/
- sbi diagnostics and examples: https://sbi.readthedocs.io/en/stable/
