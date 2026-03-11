# HH Family Inference Report: sub-643488707_ses-643583112_icephys

## Executive Summary
- Top family: `delayed_rebound_burster`
- Train loss: `128.9360`
- Hold-out loss: `68.8538`
- Generalization gap: `0.0000`
- Confidence: `high` (`1.00`)

## Dataset Split
- Training protocols: `['sweep_5', 'sweep_8', 'sweep_14']`
- Hold-out protocols: `['sweep_4']`
- Selection protocols used for retrieval/fitting: `['sweep_5', 'sweep_8', 'sweep_14']`

## Protocol Assessment
- Adequacy score: `0.80`
- Protocol counts: `{'hyperpolarizing': 2, 'depolarizing': 4, 'ramp': 0, 'noise': 0, 'other': 0}`
- Hold-out sweeps present: `True`
- Dynamic range: `20.900`
- Training-only adequacy used for selection: `0.60`
- Recommendations:
  - Add a ramp protocol to probe threshold and adaptation smoothly.
  - Add a noisy or dynamically rich current injection for stronger identifiability.

## Retrieval
- `delayed_spiker` score `5.634`: feature-profile match=2.48, target contains spikes, target shows delayed spike onset, complexity penalty=0.15
- `delayed_rebound_burster` score `4.717`: feature-profile match=1.92, target contains spikes, adaptation evidence missing, target shows delayed spike onset, hyperpolarizing sweeps show sag/rebound structure, complexity penalty=0.45
- `delayed_rebound_spiker` score `4.990`: feature-profile match=1.49, target contains spikes, target shows delayed spike onset, hyperpolarizing sweeps show sag/rebound structure, complexity penalty=0.30
- `classic_spiker` score `2.718`: feature-profile match=1.92, target contains spikes, complexity penalty=0.00

## Ranked Families
- Rank 1: `delayed_rebound_burster` | train `128.9360` | hold-out `68.8538`
  - Ranking score `354.4508` | complexity penalty `0.1500` | evidence support `0.76`
  - Pruned channels: ka, ca_t
  - Retained channels: na_fast, kdr, ka, m, ca_t, leak
  - Strengths: Held-out loss closely tracks training loss.; Ensemble uncertainty intervals are tight for the retained parameter set.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.
- Rank 2: `delayed_spiker` | train `127.5916` | hold-out `47.7551`
  - Ranking score `357.2522` | complexity penalty `0.0500` | evidence support `1.00`
  - Retained channels: na_fast, kdr, ka, leak
  - Strengths: Held-out loss closely tracks training loss.; Ensemble uncertainty intervals are tight for the retained parameter set.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.
- Rank 3: `delayed_rebound_spiker__pruned__ka` | train `127.7386` | hold-out `47.4287`
  - Ranking score `357.2534` | complexity penalty `0.0500` | evidence support `0.88`
  - Pruned channels: ca_t
  - Retained channels: na_fast, kdr, ca_t, leak
  - Strengths: Held-out loss closely tracks training loss.; Ensemble uncertainty intervals are tight for the retained parameter set.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.

## Baselines And External Hooks
- BluePyOpt direct baseline: `False` available
- BluePyOpt ephys helper path: `False` available
- SBI prior spec: `False` available
- Optional dependency summary captured for `9` tools
- Runtime platform: `Windows-11-10.0.26200-SP0`
- Torch: `2.6.0+cu124` | CUDA available: `True`

## Saved Figures
- Artifact directory: `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-643488707_fast_probe\20260311T042929Z\reports\input_nwb\artifacts`
- `protocol_overview`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-643488707_fast_probe\20260311T042929Z\reports\input_nwb\artifacts\protocol_overview.png`
- `trace_overlays`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-643488707_fast_probe\20260311T042929Z\reports\input_nwb\artifacts\trace_overlays.png`
- `heldout_trace_overlays`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-643488707_fast_probe\20260311T042929Z\reports\input_nwb\artifacts\heldout_trace_overlays.png`
- `residuals`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-643488707_fast_probe\20260311T042929Z\reports\input_nwb\artifacts\residuals.png`
- `feature_comparison`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-643488707_fast_probe\20260311T042929Z\reports\input_nwb\artifacts\feature_comparison.png`
- `family_ranking`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-643488707_fast_probe\20260311T042929Z\reports\input_nwb\artifacts\family_ranking.png`
- `parameter_uncertainty`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-643488707_fast_probe\20260311T042929Z\reports\input_nwb\artifacts\parameter_uncertainty.png`
- `channel_support`: saved -> `E:\DEVNEW\Neuron\runs\source_probes\dandi_000570_sub-643488707_fast_probe\20260311T042929Z\reports\input_nwb\artifacts\channel_support.png`
- `posterior_pairplot`: saved_raw_only

## Priority Improvements
- `Absolute real-data fit quality still has room to improve` | importance `0.95` | The top-family external holdout loss is 68.8538, which is much larger than the synthetic benchmark regime and indicates residual model mismatch.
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
- `Real-world validation breadth is still limited by missing ecosystem backends` | importance `0.32` | The local environment still cannot run the full NEURON or Allen integration paths end to end.
  - Expected benefit: Those paths would strengthen external validation more than additional synthetic tuning.
  - Next: Install and validate the NEURON backend on at least one curated imported model.
  - Next: Install AllenSDK and add a second public real-data benchmark cell.

## Scientific Caveats
- This workflow returns a ranked family of HH-style explanations, not a proof of the true biological channel inventory.
- Current-clamp voltage recordings only partly identify conductance structure unless the protocol set is sufficiently rich and priors are strong.
