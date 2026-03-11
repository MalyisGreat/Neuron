# HH Family Inference Report: sub-685740095_ses-685814154_icephys

## Executive Summary
- Top family: `delayed_rebound_burster__pruned__ca_t_ka`
- Train loss: `142.6137`
- Hold-out loss: `444.2755`
- Generalization gap: `301.6618`
- Confidence: `moderate` (`0.70`)

## Dataset Split
- Training protocols: `['sweep_4', 'sweep_5', 'sweep_23']`
- Hold-out protocols: `['sweep_17']`
- Selection protocols used for retrieval/fitting: `['sweep_4', 'sweep_5', 'sweep_23']`

## Protocol Assessment
- Adequacy score: `0.80`
- Protocol counts: `{'hyperpolarizing': 4, 'depolarizing': 2, 'ramp': 0, 'noise': 0, 'other': 0}`
- Hold-out sweeps present: `True`
- Dynamic range: `21.100`
- Training-only adequacy used for selection: `0.60`
- Recommendations:
  - Add a ramp protocol to probe threshold and adaptation smoothly.
  - Add a noisy or dynamically rich current injection for stronger identifiability.

## Retrieval
- `delayed_rebound_spiker` score `4.488`: feature-profile match=0.99, target contains spikes, target shows delayed spike onset, hyperpolarizing sweeps show sag/rebound structure, complexity penalty=0.30
- `delayed_rebound_burster` score `3.748`: feature-profile match=0.95, target contains spikes, adaptation evidence missing, target shows delayed spike onset, hyperpolarizing sweeps show sag/rebound structure, complexity penalty=0.45
- `delayed_spiker` score `4.031`: feature-profile match=0.88, target contains spikes, target shows delayed spike onset, complexity penalty=0.15
- `rebound_spiker` score `2.135`: feature-profile match=0.98, target contains spikes, hyperpolarizing sweeps show sag/rebound structure, complexity penalty=0.15

## Ranked Families
- Rank 1: `delayed_rebound_burster__pruned__ca_t_ka` | train `142.6137` | hold-out `444.2755`
  - Ranking score `409.5861` | complexity penalty `0.0500` | evidence support `0.75`
  - Retained channels: na_fast, kdr, m, leak
  - Strengths: Ensemble uncertainty intervals are tight for the retained parameter set.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.
  - Warnings: Generalization gap is non-trivial; this family may be overfitting the training sweeps.
- Rank 2: `rebound_spiker__pruned__ca_t` | train `187.6745` | hold-out `411.6773`
  - Ranking score `452.1801` | complexity penalty `0.0000` | evidence support `0.00`
  - Retained channels: na_fast, kdr, leak
  - Strengths: Ensemble uncertainty intervals are tight for the retained parameter set.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.
  - Warnings: Generalization gap is non-trivial; this family may be overfitting the training sweeps.
- Rank 3: `delayed_rebound_burster` | train `173.3544` | hold-out `563.7669`
  - Ranking score `452.8213` | complexity penalty `0.1500` | evidence support `0.75`
  - Pruned channels: ka, ca_t
  - Retained channels: na_fast, kdr, ka, m, ca_t, leak
  - Strengths: Ensemble uncertainty intervals are tight for the retained parameter set.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.
  - Warnings: Generalization gap is non-trivial; this family may be overfitting the training sweeps.

## Baselines And External Hooks
- BluePyOpt direct baseline: `False` available
- BluePyOpt ephys helper path: `False` available
- SBI prior spec: `False` available
- Optional dependency summary captured for `9` tools
- Runtime platform: `Windows-11-10.0.26200-SP0`
- Torch: `2.6.0+cu124` | CUDA available: `True`
- Collapsed equivalent variants: `1`

## Saved Figures
- Artifact directory: `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-685740095_fast_probe\20260311T041826Z\reports\input_nwb\artifacts`
- `protocol_overview`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-685740095_fast_probe\20260311T041826Z\reports\input_nwb\artifacts\protocol_overview.png`
- `trace_overlays`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-685740095_fast_probe\20260311T041826Z\reports\input_nwb\artifacts\trace_overlays.png`
- `heldout_trace_overlays`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-685740095_fast_probe\20260311T041826Z\reports\input_nwb\artifacts\heldout_trace_overlays.png`
- `residuals`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-685740095_fast_probe\20260311T041826Z\reports\input_nwb\artifacts\residuals.png`
- `feature_comparison`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-685740095_fast_probe\20260311T041826Z\reports\input_nwb\artifacts\feature_comparison.png`
- `family_ranking`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-685740095_fast_probe\20260311T041826Z\reports\input_nwb\artifacts\family_ranking.png`
- `parameter_uncertainty`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-685740095_fast_probe\20260311T041826Z\reports\input_nwb\artifacts\parameter_uncertainty.png`
- `channel_support`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-685740095_fast_probe\20260311T041826Z\reports\input_nwb\artifacts\channel_support.png`
- `posterior_pairplot`: saved_raw_only

## Priority Improvements
- `Absolute real-data fit quality still has room to improve` | importance `0.95` | The top-family external holdout loss is 444.2755, which is much larger than the synthetic benchmark regime and indicates residual model mismatch.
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
