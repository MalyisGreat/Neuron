from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

from .adapters import AllenCellTypesAdapter, JsonDatasetAdapter, ModelDBClient, NWBAdapter
from .benchmarks import BenchmarkFactory
from .backends import inspect_neuron_bundle
from .backends.torch_hh import TorchHHBackend
from .diagnostics import build_doctor_report
from .fitting import FitConfig
from .pipeline import FamilyInferencePipeline, PipelineConfig
from .reporting import render_markdown_report
from .visualization import save_report_artifacts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rank uncertainty-aware HH model families against current-clamp recordings.")
    parser.add_argument("--input-json", type=Path, default=None, help="Load a dataset from a JSON file instead of using a synthetic benchmark.")
    parser.add_argument("--input-nwb", type=Path, default=None, help="Load a dataset from an NWB file.")
    parser.add_argument("--inspect-nwb", type=Path, default=None, help="Inspect an NWB file and emit current-clamp sweep summaries.")
    parser.add_argument("--benchmark", choices=("tonic_spiker", "adapting_spiker", "rebound_burster"), default="tonic_spiker")
    parser.add_argument("--list-benchmarks", action="store_true")
    parser.add_argument("--write-example-json", type=Path, default=None, help="Write an example current-clamp dataset JSON and exit.")
    parser.add_argument("--doctor", action="store_true", help="Print runtime diagnostics and optional dependency status.")
    parser.add_argument("--modeldb-query", type=str, default=None, help="Query ModelDB NEURON models and emit a small retrieval manifest.")
    parser.add_argument("--modeldb-limit", type=int, default=5, help="Limit for ModelDB retrieval manifests.")
    parser.add_argument("--modeldb-model-id", type=int, default=None, help="Fetch a single ModelDB record by model id.")
    parser.add_argument("--allen-specimen-id", type=int, default=None, help="Emit an Allen Cell Types manifest for a specimen id.")
    parser.add_argument("--allen-model-id", type=int, default=None, help="Optional Allen neuronal model id to include in the manifest.")
    parser.add_argument("--allen-manifest-path", type=Path, default=Path("allen_manifest.json"), help="Manifest path used by AllenSDK when fetching data.")
    parser.add_argument("--inspect-neuron-bundle", type=Path, default=None, help="Inspect a local NEURON/ModelDB bundle and emit an import plan.")
    parser.add_argument("--nwb-holdout-protocol-id", dest="nwb_holdout_protocol_ids", action="append", default=[])
    parser.add_argument("--nwb-sweep-number", dest="nwb_sweep_numbers", type=int, action="append", default=[])
    parser.add_argument("--nwb-max-sweeps", type=int, default=4)
    parser.add_argument("--nwb-downsample-factor", type=int, default=10)
    parser.add_argument("--nwb-current-scale", type=float, default=1.0)
    parser.add_argument("--nwb-auto-holdout-count", type=int, default=1)
    parser.add_argument("--population-size", type=int, default=4)
    parser.add_argument("--refine-starts", type=int, default=1)
    parser.add_argument("--coordinate-rounds", type=int, default=0)
    parser.add_argument("--gradient-steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--shortlist-size", type=int, default=6)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--markdown-output", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None, help="Save figures plus the exact raw data needed to regenerate them.")
    return parser


def _emit_payload(payload: dict[str, object], output_path: Path | None = None) -> int:
    text = json.dumps(payload, indent=2)
    if output_path is not None:
        output_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    json_adapter = JsonDatasetAdapter()
    if args.list_benchmarks:
        return _emit_payload({"benchmarks": BenchmarkFactory().names()})
    if args.write_example_json is not None:
        args.write_example_json.write_text(json.dumps(json_adapter.example_payload(), indent=2) + "\n", encoding="utf-8")
        return 0
    if args.doctor:
        return _emit_payload(build_doctor_report(), args.output)
    if args.inspect_nwb is not None:
        payload = NWBAdapter().inspect_dataset(args.inspect_nwb, max_sweeps=args.nwb_max_sweeps)
        return _emit_payload(payload, args.output)
    if args.modeldb_query is not None:
        manifest = ModelDBClient().build_retrieval_manifest(args.modeldb_query, limit=args.modeldb_limit)
        return _emit_payload(manifest, args.output)
    if args.modeldb_model_id is not None:
        payload = {"model": ModelDBClient().get_model(args.modeldb_model_id)}
        return _emit_payload(payload, args.output)
    if args.allen_specimen_id is not None:
        manifest = AllenCellTypesAdapter(manifest_path=args.allen_manifest_path).build_manifest(
            specimen_id=args.allen_specimen_id,
            model_id=args.allen_model_id,
        )
        return _emit_payload(manifest, args.output)
    if args.inspect_neuron_bundle is not None:
        payload = {"neuron_bundle": inspect_neuron_bundle(args.inspect_neuron_bundle).__dict__}
        return _emit_payload(payload, args.output)
    backend = TorchHHBackend()
    benchmark = None
    if args.input_json is None and args.input_nwb is None:
        benchmark = BenchmarkFactory().build(args.benchmark, backend)
        dataset = benchmark.dataset
    elif args.input_json is not None:
        dataset = json_adapter.load_dataset(args.input_json)
    else:
        dataset = NWBAdapter().load_dataset(
            args.input_nwb,
            holdout_protocol_ids=args.nwb_holdout_protocol_ids,
            sweep_numbers=args.nwb_sweep_numbers or None,
            max_sweeps=args.nwb_max_sweeps,
            downsample_factor=args.nwb_downsample_factor,
            current_scale=args.nwb_current_scale,
            auto_holdout_count=args.nwb_auto_holdout_count,
        )
    fit = FitConfig(
        population_size=args.population_size,
        refine_starts=args.refine_starts,
        coordinate_rounds=args.coordinate_rounds,
        gradient_steps=args.gradient_steps,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    pipeline = FamilyInferencePipeline(
        backend,
        PipelineConfig(shortlist_size=args.shortlist_size, top_k=args.top_k, fit=fit),
    )
    report = pipeline.run(dataset)
    artifacts_dir = args.artifacts_dir
    if artifacts_dir is None and (args.output is not None or args.markdown_output is not None):
        anchor = args.output or args.markdown_output
        artifacts_dir = anchor.with_name(f"{anchor.stem}_artifacts")
    if artifacts_dir is not None:
        artifact_manifest = save_report_artifacts(report, dataset, backend, artifacts_dir)
        report = replace(report, metadata={**report.metadata, "artifacts": artifact_manifest})
    payload = report.to_dict()
    if benchmark is not None:
        payload["benchmark"] = {
            "name": benchmark.name,
            "description": benchmark.description,
            "ground_truth_motif_id": benchmark.ground_truth_motif_id,
            "ground_truth_parameters": benchmark.ground_truth_parameters,
        }
    if args.input_json is not None:
        payload["input_json"] = str(args.input_json)
    if args.input_nwb is not None:
        payload["input_nwb"] = str(args.input_nwb)
    text = json.dumps(payload, indent=2)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    if args.markdown_output is not None:
        args.markdown_output.write_text(render_markdown_report(report), encoding="utf-8")
    print(text)
    return 0
