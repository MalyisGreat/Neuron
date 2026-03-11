# HH Family Inference Report: sub-665691251_ses-665718232_icephys

## Executive Summary
- Top family: `rebound_spiker`
- Train loss: `123.6189`
- Hold-out loss: `69.4503`
- Generalization gap: `0.0000`
- Confidence: `high` (`0.75`)

## Dataset Split
- Training protocols: `['sweep_5', 'sweep_10', 'sweep_15']`
- Hold-out protocols: `['sweep_4']`
- Selection protocols used for retrieval/fitting: `['sweep_5', 'sweep_10', 'sweep_15']`

## Protocol Assessment
- Adequacy score: `0.80`
- Protocol counts: `{'hyperpolarizing': 2, 'depolarizing': 4, 'ramp': 0, 'noise': 0, 'other': 0}`
- Hold-out sweeps present: `True`
- Dynamic range: `16.880`
- Training-only adequacy used for selection: `0.60`
- Recommendations:
  - Add a ramp protocol to probe threshold and adaptation smoothly.
  - Add a noisy or dynamically rich current injection for stronger identifiability.

## Retrieval
- `delayed_spiker` score `5.239`: feature-profile match=2.09, target contains spikes, target shows delayed spike onset, complexity penalty=0.15
- `delayed_rebound_spiker` score `4.774`: feature-profile match=1.27, target contains spikes, target shows delayed spike onset, hyperpolarizing sweeps show sag/rebound structure, complexity penalty=0.30
- `delayed_rebound_burster` score `4.319`: feature-profile match=1.52, target contains spikes, adaptation evidence missing, target shows delayed spike onset, hyperpolarizing sweeps show sag/rebound structure, complexity penalty=0.45
- `classic_spiker` score `2.412`: feature-profile match=1.61, target contains spikes, complexity penalty=0.00
- `rebound_spiker` score `2.040`: feature-profile match=0.89, target contains spikes, hyperpolarizing sweeps show sag/rebound structure, complexity penalty=0.15
- `adapting_spiker` score `1.498`: feature-profile match=1.40, target contains spikes, adaptation evidence missing, complexity penalty=0.15

## Ranked Families
- Rank 1: `rebound_spiker` | train `123.6189` | hold-out `69.4503`
  - Ranking score `164.0412` | complexity penalty `0.0500` | evidence support `0.75`
  - Retained channels: na_fast, kdr, ca_t, leak
  - Weakly constrained: gbar_na_fast_soma, gbar_kdr_soma
  - Strengths: Held-out loss closely tracks training loss.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.
  - Warnings: Some parameters remain weakly constrained: gbar_na_fast_soma, gbar_kdr_soma
- Rank 2: `adapting_spiker` | train `172.6666` | hold-out `78.2048`
  - Ranking score `224.6542` | complexity penalty `0.0500` | evidence support `0.41`
  - Pruned channels: m
  - Retained channels: na_fast, kdr, m, leak
  - Weakly constrained: cm_uF_cm2, gbar_m_soma
  - Strengths: Held-out loss closely tracks training loss.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.
  - Warnings: Some parameters remain weakly constrained: cm_uF_cm2, gbar_m_soma
- Rank 3: `classic_spiker` | train `195.4676` | hold-out `87.1436`
  - Ranking score `254.0165` | complexity penalty `0.0000` | evidence support `0.00`
  - Retained channels: na_fast, kdr, leak
  - Strengths: Held-out loss closely tracks training loss.; Ensemble uncertainty intervals are tight for the retained parameter set.; Protocol set is reasonably informative for current-clamp conductance fitting.; Spike timing on held-out sweeps is reasonably controlled.

## Baselines And External Hooks
- BluePyOpt direct baseline: `False` available
- BluePyOpt ephys helper path: `False` available
- SBI prior spec: `False` available
- Optional dependency summary captured for `9` tools
- Runtime platform: `Windows-11-10.0.26200-SP0`
- Torch: `2.6.0+cu124` | CUDA available: `True`
- Collapsed equivalent variants: `2`

## Saved Figures
- Artifact directory: `E:\DEVNEW\Neuron\runs\long_benchmark\20260311T030446Z\cases\public_dandi_hard_cell\seed_0\artifacts`
- `protocol_overview`: saved -> `E:\DEVNEW\Neuron\runs\long_benchmark\20260311T030446Z\cases\public_dandi_hard_cell\seed_0\artifacts\protocol_overview.png`
- `trace_overlays`: saved -> `E:\DEVNEW\Neuron\runs\long_benchmark\20260311T030446Z\cases\public_dandi_hard_cell\seed_0\artifacts\trace_overlays.png`
- `heldout_trace_overlays`: saved -> `E:\DEVNEW\Neuron\runs\long_benchmark\20260311T030446Z\cases\public_dandi_hard_cell\seed_0\artifacts\heldout_trace_overlays.png`
- `residuals`: saved -> `E:\DEVNEW\Neuron\runs\long_benchmark\20260311T030446Z\cases\public_dandi_hard_cell\seed_0\artifacts\residuals.png`
- `feature_comparison`: saved -> `E:\DEVNEW\Neuron\runs\long_benchmark\20260311T030446Z\cases\public_dandi_hard_cell\seed_0\artifacts\feature_comparison.png`
- `family_ranking`: saved -> `E:\DEVNEW\Neuron\runs\long_benchmark\20260311T030446Z\cases\public_dandi_hard_cell\seed_0\artifacts\family_ranking.png`
- `parameter_uncertainty`: saved -> `E:\DEVNEW\Neuron\runs\long_benchmark\20260311T030446Z\cases\public_dandi_hard_cell\seed_0\artifacts\parameter_uncertainty.png`
- `channel_support`: saved -> `E:\DEVNEW\Neuron\runs\long_benchmark\20260311T030446Z\cases\public_dandi_hard_cell\seed_0\artifacts\channel_support.png`
- `posterior_pairplot`: saved_raw_only

## Priority Improvements
- `Absolute real-data fit quality still has room to improve` | importance `0.95` | The top-family external holdout loss is 69.4503, which is much larger than the synthetic benchmark regime and indicates residual model mismatch.
  - Expected benefit: Improving the front-end data/model match should reduce waveform mismatch on real public cells.
  - Next: Validate the reduced backend against a NEURON reference once the NEURON dependency is available.
  - Next: Test richer real-data presets with more than one curated public cell before changing global defaults.
  - Next: Keep current-scale tuning train-only and compare against the BluePyOpt baseline on the same split.
- `Training protocol richness is the main bottleneck` | importance `0.70` | Training-only protocol adequacy is 0.60, with missing coverage in ramp, dynamic/noisy.
  - Expected benefit: Better identifiability, stronger family separation, and tighter uncertainty intervals.
  - Next: Add a ramp protocol to probe threshold and adaptation smoothly.
  - Next: Add a noisy or dynamically rich current injection for stronger identifiability.
  - Next: Reserve at least one sweep family as held-out evaluation.
- `Some top-family parameters remain weakly constrained` | importance `0.64` | The current top family still reports weakly constrained parameters: gbar_na_fast_soma, gbar_kdr_soma
  - Expected benefit: Additional priors or more informative protocols should shrink the uncertainty family.
  - Next: Add richer stimuli or stronger priors before interpreting weakly constrained parameters biologically.
  - Next: Promote SBI diagnostics once the probabilistic inference path is active for this dataset.
- `The top family is not separated by a large margin` | importance `0.62` | The top two families are only 8.755 holdout-loss units apart (12.6% of the top-family holdout loss).
  - Expected benefit: A richer motif library or more informative protocols should make ranking more decisive.
  - Next: Add another held-out protocol family, ideally a ramp or dynamically rich current.
  - Next: Expand the curated reduced-model library with motifs targeted at brief-pulse and mixed rebound responses.
  - Next: Compare the current top family against a BluePyOpt baseline on the same train/test split.
- `Real-world validation breadth is still limited by missing ecosystem backends` | importance `0.32` | The local environment still cannot run the full NEURON or Allen integration paths end to end.
  - Expected benefit: Those paths would strengthen external validation more than additional synthetic tuning.
  - Next: Install and validate the NEURON backend on at least one curated imported model.
  - Next: Install AllenSDK and add a second public real-data benchmark cell.

## Scientific Caveats
- This workflow returns a ranked family of HH-style explanations, not a proof of the true biological channel inventory.
- Current-clamp voltage recordings only partly identify conductance structure unless the protocol set is sufficiently rich and priors are strong.
- The top family still contains weakly constrained parameters; interpret them as a family-level uncertainty region, not a precise truth.
