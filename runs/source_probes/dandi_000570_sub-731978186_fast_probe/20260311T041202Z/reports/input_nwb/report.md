# HH Family Inference Report: sub-731978186_ses-732044941_icephys

## Executive Summary
- Top family: `adapting_spiker`
- Train loss: `279.3749`
- Hold-out loss: `363.1528`
- Generalization gap: `83.7779`
- Confidence: `moderate` (`0.70`)

## Dataset Split
- Training protocols: `['sweep_4', 'sweep_15', 'sweep_21']`
- Hold-out protocols: `['sweep_14']`
- Selection protocols used for retrieval/fitting: `['sweep_4', 'sweep_15', 'sweep_21']`

## Protocol Assessment
- Adequacy score: `0.80`
- Protocol counts: `{'hyperpolarizing': 4, 'depolarizing': 3, 'ramp': 0, 'noise': 0, 'other': 0}`
- Hold-out sweeps present: `True`
- Dynamic range: `22.000`
- Training-only adequacy used for selection: `0.60`
- Recommendations:
  - Add a ramp protocol to probe threshold and adaptation smoothly.
  - Add a noisy or dynamically rich current injection for stronger identifiability.

## Retrieval
- `classic_spiker` score `3.297`: feature-profile match=1.80, target contains spikes, complexity penalty=0.00
- `adapting_spiker` score `2.746`: feature-profile match=1.95, target contains spikes, adaptation evidence missing, complexity penalty=0.15
- `delayed_spiker` score `2.527`: feature-profile match=1.98, target contains spikes, delay evidence missing, complexity penalty=0.15
- `rebound_spiker` score `1.838`: feature-profile match=1.19, target contains spikes, rebound evidence missing, complexity penalty=0.15

## Ranked Families
- Rank 1: `adapting_spiker` | train `279.3749` | hold-out `363.1528`
  - Ranking score `543.4072` | complexity penalty `0.0500` | evidence support `0.44`
  - Pruned channels: m
  - Retained channels: na_fast, kdr, m, leak
  - Strengths: Ensemble uncertainty intervals are tight for the retained parameter set.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.
  - Warnings: Generalization gap is non-trivial; this family may be overfitting the training sweeps.
- Rank 2: `rebound_spiker` | train `278.2597` | hold-out `353.5698`
  - Ranking score `544.5392` | complexity penalty `0.0500` | evidence support `0.75`
  - Pruned channels: ca_t
  - Retained channels: na_fast, kdr, ca_t, leak
  - Strengths: Ensemble uncertainty intervals are tight for the retained parameter set.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.
  - Warnings: Generalization gap is non-trivial; this family may be overfitting the training sweeps.
- Rank 3: `classic_spiker` | train `287.2799` | hold-out `369.0937`
  - Ranking score `561.6648` | complexity penalty `0.0000` | evidence support `0.00`
  - Retained channels: na_fast, kdr, leak
  - Strengths: Ensemble uncertainty intervals are tight for the retained parameter set.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.
  - Warnings: Generalization gap is non-trivial; this family may be overfitting the training sweeps.

## Baselines And External Hooks
- BluePyOpt direct baseline: `False` available
- BluePyOpt ephys helper path: `False` available
- SBI prior spec: `False` available
- Optional dependency summary captured for `9` tools
- Runtime platform: `Windows-11-10.0.26200-SP0`
- Torch: `2.6.0+cu124` | CUDA available: `True`

## Saved Figures
- Artifact directory: `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-731978186_fast_probe\20260311T041202Z\reports\input_nwb\artifacts`
- `protocol_overview`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-731978186_fast_probe\20260311T041202Z\reports\input_nwb\artifacts\protocol_overview.png`
- `trace_overlays`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-731978186_fast_probe\20260311T041202Z\reports\input_nwb\artifacts\trace_overlays.png`
- `heldout_trace_overlays`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-731978186_fast_probe\20260311T041202Z\reports\input_nwb\artifacts\heldout_trace_overlays.png`
- `residuals`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-731978186_fast_probe\20260311T041202Z\reports\input_nwb\artifacts\residuals.png`
- `feature_comparison`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-731978186_fast_probe\20260311T041202Z\reports\input_nwb\artifacts\feature_comparison.png`
- `family_ranking`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-731978186_fast_probe\20260311T041202Z\reports\input_nwb\artifacts\family_ranking.png`
- `parameter_uncertainty`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-731978186_fast_probe\20260311T041202Z\reports\input_nwb\artifacts\parameter_uncertainty.png`
- `channel_support`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-731978186_fast_probe\20260311T041202Z\reports\input_nwb\artifacts\channel_support.png`
- `posterior_pairplot`: saved_raw_only

## Priority Improvements
- `Absolute real-data fit quality still has room to improve` | importance `0.95` | The top-family external holdout loss is 363.1528, which is much larger than the synthetic benchmark regime and indicates residual model mismatch.
  - Expected benefit: Improving the front-end data/model match should reduce waveform mismatch on real public cells.
  - Next: Validate the reduced backend against a NEURON reference once the NEURON dependency is available.
  - Next: Test richer real-data presets with more than one curated public cell before changing global defaults.
  - Next: Keep current-scale tuning train-only and compare against the BluePyOpt baseline on the same split.
- `The top family is not separated by a large margin` | importance `0.90` | The top two families are only 0.000 holdout-loss units apart (0.0% of the top-family holdout loss).
  - Expected benefit: A richer motif library or more informative protocols should make ranking more decisive.
  - Next: Add another held-out protocol family, ideally a ramp or dynamically rich current.
  - Next: Expand the curated reduced-model library with motifs targeted at brief-pulse and mixed rebound responses.
  - Next: Compare the current top family against a BluePyOpt baseline on the same train/test split.
- `Training protocol richness is the main bottleneck` | importance `0.70` | Training-only protocol adequacy is 0.60, with missing coverage in ramp, dynamic/noisy.
  - Expected benefit: Better identifiability, stronger family separation, and tighter uncertainty intervals.
  - Next: Add a ramp protocol to probe threshold and adaptation smoothly.
  - Next: Add a noisy or dynamically rich current injection for stronger identifiability.
  - Next: Reserve at least one sweep family as held-out evaluation.
- `Confidence is not yet high on the real-data result` | importance `0.45` | The current top-family confidence is moderate with support score 0.70.
  - Expected benefit: Addressing the top-ranked bottlenecks should turn the result from plausible to better-supported.
  - Next: Add a ramp protocol to probe threshold and adaptation smoothly.
  - Next: Add a noisy or dynamically rich current injection for stronger identifiability.
- `Real-world validation breadth is still limited by missing ecosystem backends` | importance `0.32` | The local environment still cannot run the full NEURON or Allen integration paths end to end.
  - Expected benefit: Those paths would strengthen external validation more than additional synthetic tuning.
  - Next: Install and validate the NEURON backend on at least one curated imported model.
  - Next: Install AllenSDK and add a second public real-data benchmark cell.

## Scientific Caveats
- This workflow returns a ranked family of HH-style explanations, not a proof of the true biological channel inventory.
- Current-clamp voltage recordings only partly identify conductance structure unless the protocol set is sufficiently rich and priors are strong.
