# HH Family Inference Task Breakdown

## Completed In This Repo

1. Created an isolated subproject with its own package, architecture document, benchmarks, and tests.
2. Implemented a Python IR for morphology, mechanisms, parameters, protocols, recordings, and ranked outputs.
3. Added a working single-compartment HH execution backend in PyTorch/NumPy.
4. Added motif retrieval before fitting.
5. Added hybrid fitting and held-out evaluation.
6. Added uncertainty intervals and weak-constraint flags.
7. Added pruning-and-refit support for low-evidence optional channels.
8. Added protocol adequacy assessment and scientific caveats.
9. Added optional adapters for NWB, Allen, ModelDB, NEURON, Jaxley, BluePyOpt, and SBI.
10. Added a JSON dataset adapter and example dataset so the system can ingest real traces now.
11. Added machine-readable JSON output and Markdown reporting.
12. Added synthetic benchmark metrics and automated verification.
13. Added runtime diagnostics plus CLI-accessible ModelDB, Allen, and NEURON bundle inspection utilities.
14. Added a figure-and-artifact bundle that saves overlays, held-out diagnostics, feature plots, family-ranking plots, uncertainty plots, channel-support plots, and the exact raw data needed to regenerate them.
15. Added a complete-run orchestrator plus a Python 3.12 environment setup script for end-to-end execution.

## Next Serious Steps

1. Exercise the NWB and Allen paths on real downloadable recordings once `pynwb` and `allensdk` are installed.
2. Run the new ModelDB retrieval manifest and NEURON bundle inspection flow on curated downloaded repositories, then capture actual compile outcomes.
3. Add a concrete NEURON execution bridge for curated imported models.
4. Add SBI-based posterior refinement on top of the current empirical ensemble.
5. Add multicompartment region-level fitting only after the reduced-model path is stable on real data.
