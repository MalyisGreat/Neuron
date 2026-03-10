# Research Sources

This subproject was scoped against primary documentation and project-maintained resources rather than secondary summaries.

## Verified Sources

- ModelDB home and API docs:
  - https://modeldb.science/
  - https://modeldb.science/api/v1/docs
- ModelDB searchable catalog:
  - https://modeldb.science/ModelList
- NEURON documentation:
  - https://nrn.readthedocs.io/
- CoreNEURON documentation:
  - https://nrn.readthedocs.io/en/latest/coreneuron/index.html
- NWB overview:
  - https://nwb-overview.readthedocs.io/
- AllenSDK Cell Types examples:
  - https://allensdk.readthedocs.io/en/latest/_static/examples/nb/cell_types.html
  - https://allensdk.readthedocs.io/en/latest/_static/examples/nb/biophysical_models.html
- eFEL docs:
  - https://efel.readthedocs.io/
- IPFX docs:
  - https://ipfx.readthedocs.io/
- BluePyOpt docs:
  - https://bluepyopt.readthedocs.io/
- SBI docs:
  - https://sbi-dev.github.io/sbi/
- Open Source Brain docs on model conversion limits:
  - https://docs.opensourcebrain.org/

## Architecture Consequences

- The code treats the Python IR as the stable product boundary because ModelDB, Allen, NEURON, and optional reduced-model backends all need different execution details.
- The default import and legacy-execution story is NEURON-oriented because NMODL mechanisms remain the most common interoperable representation in the ecosystem.
- NWB is the preferred recording ingest path because intracellular current-clamp sweeps are directly representable there and Allen exposes that format.
- Feature extraction, optimization baselines, and posterior inference are adapterized because the current machine does not have the heavier neuroscience stack installed.
- NeuroML is treated as a bonus interoperability path, not as a day-one universal conversion layer.

## Notes Captured On 2026-03-09

- ModelDB exposes an API and searchable catalog, which is why this repo includes a retrieval client rather than assuming manual downloads only.
- NEURON and CoreNEURON remain the practical compatibility target for legacy membrane models, which is why the backend policy is NEURON-first for imported code.
- AllenSDK still exposes Cell Types and biophysical model workflows tied to downloadable data, which is why Allen is treated as a benchmark and prior source.
- NWB remains the cleanest container for intracellular electrophysiology recordings, so it is the preferred ingest path once `pynwb` is installed.
- eFEL, IPFX, BluePyOpt, and sbi each have clear maintained documentation and remain reasonable integration points for feature extraction, QC, baseline optimization, and posterior inference.
