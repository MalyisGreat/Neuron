# Public Data Sources

This document tracks which public intracellular electrophysiology sources are worth using for this project, and what the local scans and probe runs actually showed.

## Official sources worth prioritizing

1. DANDI Archive
   - Why it matters: public NWB-first neurophysiology archive with programmatic download support and direct asset APIs.
   - Best use here: reproducible real current-clamp benchmark cells and future benchmark-panel expansion.
   - References:
     - https://docs.dandiarchive.org/
     - https://docs.dandiarchive.org/api/rest-api/

2. Allen Cell Types Database
   - Why it matters: whole-cell current-clamp recordings, electrophysiology feature workflows, and downloadable NWB-backed data surfaces.
   - Best use here: broader real-data benchmarking and comparison against Allen feature/QC conventions.
   - References:
     - https://allensdk.readthedocs.io/en/latest/_static/examples/nb/cell_types.html
     - https://allensdk.readthedocs.io/en/latest/installation.html

3. Allen biophysical model downloads
   - Why it matters: paired recordings plus biophysical model assets are useful once the NEURON path is fully validated.
   - Best use here: future trace-plus-model benchmarking after the Windows NEURON/Allen dependency path is unblocked.
   - Reference:
     - https://allensdk.readthedocs.io/

4. NWB documentation
   - Why it matters: the real-data path is NWB-first, and clamp-mode/unit handling must stay aligned with the format.
   - Reference:
     - https://nwb-overview.readthedocs.io/

## Local DANDI 000570 scan

The local scan bundle is:

- `runs/public_source_scan/20260310T142531Z`

It scores cached NWB files using:

- protocol adequacy on the recommended four-sweep subset
- current dynamic range
- paired sweep count
- training-sweep spike activity

This score is only a triage heuristic. It is not a fit-quality metric.

### Highest-scoring cached candidates

1. `sub-685740095`
   - Scan score: `0.8425`
   - Recommended sweeps: `4, 5, 17, 23`
   - Holdout: `17`
   - Dynamic range: `2109.999946 pA`

2. `sub-665691251`
   - Scan score: `0.8375`
   - Recommended sweeps: `4, 5, 10, 15`
   - Holdout: `4`
   - Dynamic range: `2109.999946 pA`

3. `sub-731978186`
   - Scan score: `0.8350`
   - Recommended sweeps: `21, 4, 14, 15`
   - Holdout: `14`
   - Dynamic range: `2199.999946 pA`

4. `sub-643488707`
   - Scan score: `0.8325`
   - Recommended sweeps: `4, 5, 8, 14`
   - Holdout: `4`
   - Dynamic range: `2089.999944 pA`

## What the probe runs showed

The scan helped pick candidates, but the probe runs made the current bottleneck clear.

### Ready reference

- `sub-1029212302`
- Best stable run: `runs/prepared_training/dandi_000570_sub-1029212302/20260310T132202Z`
- Top family: `rebound_burster`
- Holdout loss: `11.0904`

### Hard contrastive reference

- `sub-665691251`
- Best stable run: `runs/second_public_adaptive_delay/20260310T101751Z`
- Top family: `delayed_spiker`
- Holdout loss: `72.9405`

### New fast source probes

- `sub-685740095`
  - Fast probe: `runs/source_probes/dandi_000570_sub-685740095_fast_probe/20260310T145720Z`
  - Top family: `rebound_burster`
  - Holdout loss: `1377.0389`

- `sub-731978186`
  - Fast probe: `runs/source_probes/dandi_000570_sub-731978186_fast_probe/20260310T150304Z`
  - Top family: `rebound_burster`
  - Holdout loss: `1559.6132`

### Interpretation

The source scan is still useful, but it is not enough on its own. These richer public cells are not failing because the source archive is low quality; they are failing because the current reduced single-compartment HH family library and current-scaling assumptions are not expressive enough for them.

## Current source recommendation order

1. Keep `sub-1029212302` as the stable ready reference.
2. Keep `sub-665691251` as the hard contrastive reference.
3. Use the public-source scan to triage future candidates before probing them.
4. Prefer `sub-643488707` for the next unexplored public probe, because `sub-685740095` and `sub-731978186` were already shown to be poor fits under the current fast-probe setup.
5. Do not promote a new source to the default benchmark panel unless it survives a real holdout evaluation, not just a source-scan score.
