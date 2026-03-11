# HH Family Inference Report: tonic_spiker_synthetic

## Executive Summary
- Top family: `classic_spiker`
- Train loss: `0.0449`
- Hold-out loss: `0.0432`
- Generalization gap: `0.0000`
- Confidence: `high` (`1.00`)

## Dataset Split
- Training protocols: `['hyperpolarizing_train', 'depolarizing_train']`
- Hold-out protocols: `['ramp_holdout']`
- Selection protocols used for retrieval/fitting: `['hyperpolarizing_train', 'depolarizing_train']`

## Protocol Assessment
- Adequacy score: `0.95`
- Protocol counts: `{'hyperpolarizing': 1, 'depolarizing': 2, 'ramp': 1, 'noise': 0, 'other': 0}`
- Hold-out sweeps present: `True`
- Dynamic range: `9.500`
- Training-only adequacy used for selection: `0.60`
- Recommendations:
  - Add a noisy or dynamically rich current injection for stronger identifiability.

## Retrieval
- `rebound_spiker` score `4.893`: feature-profile match=1.04, target contains spikes, target shows rebound spiking, hyperpolarizing sweeps show sag/rebound structure, complexity penalty=0.15
- `rebound_burster` score `4.538`: feature-profile match=1.39, target contains spikes, adaptation evidence missing, target shows rebound spiking, hyperpolarizing sweeps show sag/rebound structure, complexity penalty=0.30
- `delayed_rebound_spiker` score `3.937`: feature-profile match=1.04, target contains spikes, delay evidence missing, target shows rebound spiking, hyperpolarizing sweeps show sag/rebound structure, complexity penalty=0.30
- `delayed_rebound_burster` score `3.730`: feature-profile match=1.53, target contains spikes, adaptation evidence missing, delay evidence missing, target shows rebound spiking, hyperpolarizing sweeps show sag/rebound structure, complexity penalty=0.45
- `classic_spiker` score `1.715`: feature-profile match=1.11, target contains spikes, complexity penalty=0.00
- `adapting_spiker` score `0.778`: feature-profile match=0.88, target contains spikes, adaptation evidence missing, complexity penalty=0.15

## Ranked Families
- Rank 1: `classic_spiker` | train `0.0449` | hold-out `0.0432`
  - Ranking score `0.0798` | complexity penalty `0.0000` | evidence support `0.00`
  - Retained channels: na_fast, kdr, leak
  - Strengths: Held-out loss closely tracks training loss.; Ensemble uncertainty intervals are tight for the retained parameter set.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.
- Rank 2: `rebound_burster` | train `128.4810` | hold-out `201.9122`
  - Ranking score `254.4838` | complexity penalty `0.1000` | evidence support `0.67`
  - Pruned channels: m, ca_t
  - Retained channels: na_fast, kdr, m, ca_t, leak
  - Strengths: Ensemble uncertainty intervals are tight for the retained parameter set.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.
  - Warnings: Generalization gap is non-trivial; this family may be overfitting the training sweeps.
- Rank 3: `adapting_spiker` | train `118.6208` | hold-out `222.8577`
  - Ranking score `254.9371` | complexity penalty `0.0500` | evidence support `0.00`
  - Pruned channels: m
  - Retained channels: na_fast, kdr, m, leak
  - Strengths: Ensemble uncertainty intervals are tight for the retained parameter set.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.
  - Warnings: Generalization gap is non-trivial; this family may be overfitting the training sweeps.

## Baselines And External Hooks
- BluePyOpt direct baseline: `False` available
- BluePyOpt ephys helper path: `False` available
- SBI prior spec: `False` available
- Optional dependency summary captured for `9` tools
- Runtime platform: `Windows-11-10.0.26200-SP0`
- Torch: `2.6.0+cu124` | CUDA available: `True`
- Collapsed equivalent variants: `5`

## Saved Figures
- Artifact directory: `E:\DEVNEW\Neuron\upgraded_benchmark_v2_artifacts`
- `protocol_overview`: saved -> `E:\DEVNEW\Neuron\upgraded_benchmark_v2_artifacts\protocol_overview.png`
- `trace_overlays`: saved -> `E:\DEVNEW\Neuron\upgraded_benchmark_v2_artifacts\trace_overlays.png`
- `heldout_trace_overlays`: saved -> `E:\DEVNEW\Neuron\upgraded_benchmark_v2_artifacts\heldout_trace_overlays.png`
- `residuals`: saved -> `E:\DEVNEW\Neuron\upgraded_benchmark_v2_artifacts\residuals.png`
- `feature_comparison`: saved -> `E:\DEVNEW\Neuron\upgraded_benchmark_v2_artifacts\feature_comparison.png`
- `family_ranking`: saved -> `E:\DEVNEW\Neuron\upgraded_benchmark_v2_artifacts\family_ranking.png`
- `parameter_uncertainty`: saved -> `E:\DEVNEW\Neuron\upgraded_benchmark_v2_artifacts\parameter_uncertainty.png`
- `channel_support`: saved -> `E:\DEVNEW\Neuron\upgraded_benchmark_v2_artifacts\channel_support.png`
- `posterior_pairplot`: saved_raw_only

## Priority Improvements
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
