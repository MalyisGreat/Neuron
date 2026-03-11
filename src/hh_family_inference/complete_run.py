from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from .adapters import AllenCellTypesAdapter, BluePyOptBaselineAdapter, DandiPublicClient, JsonDatasetAdapter, ModelDBClient, NWBAdapter, OptionalDependencyUnavailable
from .benchmarks import BenchmarkFactory
from .backends import inspect_neuron_bundle
from .backends.torch_hh import TorchHHBackend
from .calibration import calibrate_nwb_current_scale
from .diagnostics import build_doctor_report
from .fitting import FitConfig
from .metrics import run_benchmark_metrics
from .pipeline import EscalationConfig, FamilyInferencePipeline, PipelineConfig
from .reporting import render_markdown_report
from .two_stage import TwoStageTemplateConfig, render_two_stage_markdown, run_two_stage_template_followup
from .visualization import save_benchmark_artifacts, save_report_artifacts


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CompleteRunConfig:
    output_root: Path
    benchmarks: tuple[str, ...]
    fit: FitConfig
    shortlist_size: int = 6
    retrieval_diversity_bonus: float = 0.0
    top_k: int = 3
    adaptive_refit_top_n: int = 0
    adaptive_refit_score_tolerance: float = 0.0
    adaptive_refit_population_size: int | None = None
    adaptive_refit_refine_starts: int | None = None
    adaptive_refit_coordinate_rounds: int | None = None
    enable_two_stage_templates: bool = False
    two_stage_stage1_top_n: int = 2
    two_stage_template_limit: int = 4
    two_stage_top_k: int = 3
    include_tests: bool = True
    input_json: Path | None = None
    input_nwb: Path | None = None
    nwb_holdout_protocol_ids: tuple[str, ...] = ()
    nwb_sweep_numbers: tuple[int, ...] = ()
    nwb_max_sweeps: int | None = None
    nwb_downsample_factor: int = 1
    nwb_current_scale: float = 1.0
    nwb_current_scale_grid: tuple[float, ...] = ()
    nwb_auto_holdout_count: int = 0
    dandi_dandiset_id: str | None = None
    dandi_version: str = "draft"
    dandi_asset_path: str | None = None
    dandi_download_dir: Path | None = None
    dandi_max_size_bytes: int | None = None
    modeldb_query: str | None = None
    modeldb_limit: int = 5
    allen_specimen_id: int | None = None
    allen_model_id: int | None = None
    allen_manifest_path: Path = Path("allen_manifest.json")
    neuron_bundle: Path | None = None
    run_bluepyopt_baseline: bool = False
    bluepyopt_generations: int = 6
    bluepyopt_offspring_size: int = 12


@dataclass(frozen=True)
class RunLogger:
    log_path: Path
    events_path: Path

    def log(self, message: str, **payload: Any) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        line = f"[{timestamp}] {message}"
        if payload:
            line = f"{line} | {json.dumps(payload, sort_keys=True)}"
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        event = {"timestamp": timestamp, "message": message, **payload}
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
        print(line, flush=True)


def _build_escalation_config(config: CompleteRunConfig) -> EscalationConfig | None:
    if config.adaptive_refit_top_n <= 0:
        return None
    return EscalationConfig(
        top_n=config.adaptive_refit_top_n,
        score_tolerance=config.adaptive_refit_score_tolerance,
        fit=FitConfig(
            population_size=config.adaptive_refit_population_size or config.fit.population_size,
            search_generations=config.fit.search_generations,
            elite_fraction=config.fit.elite_fraction,
            refine_starts=config.adaptive_refit_refine_starts or config.fit.refine_starts,
            coordinate_rounds=(
                config.adaptive_refit_coordinate_rounds
                if config.adaptive_refit_coordinate_rounds is not None
                else config.fit.coordinate_rounds
            ),
            coordinate_step_scale=config.fit.coordinate_step_scale,
            gradient_steps=config.fit.gradient_steps,
            learning_rate=config.fit.learning_rate,
            bootstrap_fraction=config.fit.bootstrap_fraction,
            ensemble_size=config.fit.ensemble_size,
            heldout_weight=config.fit.heldout_weight,
            internal_validation_weight=config.fit.internal_validation_weight,
            loss_weights=config.fit.loss_weights,
            enable_pruning=config.fit.enable_pruning,
            pruning_activity_threshold=config.fit.pruning_activity_threshold,
            pruning_score_tolerance=config.fit.pruning_score_tolerance,
            use_passive_seed=config.fit.use_passive_seed,
            complexity_penalty_base=config.fit.complexity_penalty_base,
            evidence_complexity_discount=config.fit.evidence_complexity_discount,
            seed=config.fit.seed,
            search_seed_offsets=config.fit.search_seed_offsets,
        ),
    )


def _build_two_stage_config(config: CompleteRunConfig) -> TwoStageTemplateConfig | None:
    if not config.enable_two_stage_templates:
        return None
    stage2_fit = FitConfig(
        population_size=max(config.fit.population_size, 6),
        search_generations=config.fit.search_generations,
        elite_fraction=config.fit.elite_fraction,
        refine_starts=max(config.fit.refine_starts, 2),
        coordinate_rounds=max(config.fit.coordinate_rounds, 1),
        coordinate_step_scale=config.fit.coordinate_step_scale,
        gradient_steps=config.fit.gradient_steps,
        learning_rate=config.fit.learning_rate,
        bootstrap_fraction=config.fit.bootstrap_fraction,
        ensemble_size=config.fit.ensemble_size,
        heldout_weight=config.fit.heldout_weight,
        internal_validation_weight=config.fit.internal_validation_weight,
        loss_weights=config.fit.loss_weights,
        enable_pruning=config.fit.enable_pruning,
        pruning_activity_threshold=config.fit.pruning_activity_threshold,
        pruning_score_tolerance=config.fit.pruning_score_tolerance,
        use_passive_seed=True,
        complexity_penalty_base=config.fit.complexity_penalty_base,
        evidence_complexity_discount=config.fit.evidence_complexity_discount,
        seed=config.fit.seed,
        search_seed_offsets=config.fit.search_seed_offsets,
    )
    return TwoStageTemplateConfig(
        stage1_top_n=config.two_stage_stage1_top_n,
        template_limit=config.two_stage_template_limit,
        top_k=config.two_stage_top_k,
        fit=stage2_fit,
    )


def run_complete_workflow(config: CompleteRunConfig) -> dict[str, Any]:
    run_dir = _create_run_dir(config.output_root)
    logger = RunLogger(log_path=run_dir / "run.log", events_path=run_dir / "events.jsonl")
    logger.log(
        "complete_run_started",
        run_dir=str(run_dir.resolve()),
        benchmarks=list(config.benchmarks),
        include_tests=config.include_tests,
        fit_config={
            "population_size": config.fit.population_size,
            "search_generations": config.fit.search_generations,
            "elite_fraction": config.fit.elite_fraction,
            "refine_starts": config.fit.refine_starts,
            "coordinate_rounds": config.fit.coordinate_rounds,
            "gradient_steps": config.fit.gradient_steps,
            "learning_rate": config.fit.learning_rate,
            "internal_validation_weight": config.fit.internal_validation_weight,
            "use_passive_seed": config.fit.use_passive_seed,
            "complexity_penalty_base": config.fit.complexity_penalty_base,
            "evidence_complexity_discount": config.fit.evidence_complexity_discount,
            "search_seed_offsets": list(config.fit.search_seed_offsets),
            "loss_weights": {
                "waveform": config.fit.loss_weights.waveform,
                "spike_timing": config.fit.loss_weights.spike_timing,
                "feature": config.fit.loss_weights.feature,
                "subthreshold": config.fit.loss_weights.subthreshold,
                "derivative": config.fit.loss_weights.derivative,
                "alignment": config.fit.loss_weights.alignment,
                "sparsity": config.fit.loss_weights.sparsity,
                "pathology": config.fit.loss_weights.pathology,
            },
            "seed": config.fit.seed,
        },
        adaptive_refit={
            "top_n": config.adaptive_refit_top_n,
            "score_tolerance": config.adaptive_refit_score_tolerance,
            "population_size": config.adaptive_refit_population_size,
            "refine_starts": config.adaptive_refit_refine_starts,
            "coordinate_rounds": config.adaptive_refit_coordinate_rounds,
        },
        two_stage_templates={
            "enabled": config.enable_two_stage_templates,
            "stage1_top_n": config.two_stage_stage1_top_n,
            "template_limit": config.two_stage_template_limit,
            "top_k": config.two_stage_top_k,
        },
    )

    backend = TorchHHBackend()
    escalation = _build_escalation_config(config)
    pipeline = FamilyInferencePipeline(
        backend,
        PipelineConfig(
            shortlist_size=config.shortlist_size,
            retrieval_diversity_bonus=config.retrieval_diversity_bonus,
            top_k=config.top_k,
            fit=config.fit,
            escalation=escalation,
        ),
        progress_callback=logger.log,
    )

    doctor_path = run_dir / "doctor.json"
    doctor = build_doctor_report(ROOT)
    _write_json(doctor_path, doctor)
    logger.log("doctor_saved", path=str(doctor_path.resolve()))

    template_dir = run_dir / "templates"
    template_dir.mkdir(parents=True, exist_ok=True)
    template_path = template_dir / "example_dataset.json"
    _write_json(template_path, JsonDatasetAdapter().example_payload())
    logger.log("template_saved", path=str(template_path.resolve()))

    verification = None
    if config.include_tests:
        logger.log("verification_started")
        verification = _run_verification(run_dir / "verification")
        logger.log("verification_completed", exit_code=verification["exit_code"])

    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, Any] = {}
    manifests_dir = run_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    benchmark_reports = []
    factory = BenchmarkFactory()
    for benchmark_name in config.benchmarks:
        logger.log("benchmark_started", benchmark=benchmark_name)
        case = factory.build(benchmark_name, backend)
        benchmark_dir = reports_dir / benchmark_name
        benchmark_report = _run_dataset_report(
            pipeline=pipeline,
            backend=backend,
            dataset=case.dataset,
            output_dir=benchmark_dir,
            logger=logger,
            fit_config=config.fit,
            two_stage_config=_build_two_stage_config(config),
            run_bluepyopt_baseline=config.run_bluepyopt_baseline,
            bluepyopt_generations=config.bluepyopt_generations,
            bluepyopt_offspring_size=config.bluepyopt_offspring_size,
            benchmark_meta={
                "name": case.name,
                "description": case.description,
                "ground_truth_motif_id": case.ground_truth_motif_id,
                "ground_truth_parameters": case.ground_truth_parameters,
            },
        )
        benchmark_reports.append(benchmark_report)
        logger.log(
            "benchmark_completed",
            benchmark=benchmark_name,
            dataset_id=benchmark_report["dataset_id"],
            top_family=benchmark_report["top_family"],
            holdout_loss=benchmark_report["holdout_loss"],
        )

    datasets: dict[str, Any] = {}
    if config.input_json is not None:
        logger.log("input_json_started", path=str(config.input_json.resolve()))
        dataset = JsonDatasetAdapter().load_dataset(config.input_json)
        datasets["input_json"] = _run_dataset_report(
            pipeline=pipeline,
            backend=backend,
            dataset=dataset,
            output_dir=reports_dir / "input_json",
            logger=logger,
            fit_config=config.fit,
            two_stage_config=_build_two_stage_config(config),
            run_bluepyopt_baseline=config.run_bluepyopt_baseline,
            bluepyopt_generations=config.bluepyopt_generations,
            bluepyopt_offspring_size=config.bluepyopt_offspring_size,
            source_meta={"input_json": str(config.input_json.resolve())},
        )
        logger.log(
            "input_json_completed",
            path=str(config.input_json.resolve()),
            top_family=datasets["input_json"]["top_family"],
            holdout_loss=datasets["input_json"]["holdout_loss"],
        )
    resolved_input_nwb = config.input_nwb
    if resolved_input_nwb is None and config.dandi_dandiset_id:
        logger.log(
            "dandi_download_started",
            dandiset_id=config.dandi_dandiset_id,
            version=config.dandi_version,
            asset_path=config.dandi_asset_path,
            max_size_bytes=config.dandi_max_size_bytes,
        )
        dandi_manifest = DandiPublicClient().build_download_manifest(
            config.dandi_dandiset_id,
            config.dandi_version,
            path=config.dandi_asset_path,
            max_size_bytes=config.dandi_max_size_bytes,
        )
        download_root = config.dandi_download_dir or (ROOT / "real_data" / f"dandi_{config.dandi_dandiset_id}")
        local_nwb_path = download_root / config.dandi_version / Path(str(dandi_manifest["path"]))
        resolved_input_nwb = DandiPublicClient().download_asset(
            str(dandi_manifest["asset_id"]),
            local_nwb_path,
            expected_size=int(dandi_manifest["size"]),
        )
        dandi_manifest["local_path"] = str(resolved_input_nwb.resolve())
        manifests["dandi"] = dandi_manifest
        dandi_path = manifests_dir / "dandi_manifest.json"
        _write_json(dandi_path, dandi_manifest)
        logger.log(
            "dandi_download_completed",
            local_path=str(resolved_input_nwb.resolve()),
            size=dandi_manifest["size"],
            manifest_path=str(dandi_path.resolve()),
        )
    if resolved_input_nwb is not None:
        logger.log("input_nwb_started", path=str(resolved_input_nwb.resolve()))
        try:
            nwb_adapter = NWBAdapter()
            inspection = nwb_adapter.inspect_dataset(resolved_input_nwb, max_sweeps=config.nwb_max_sweeps)
            inspection_path = manifests_dir / "input_nwb_inspection.json"
            _write_json(inspection_path, inspection)
            logger.log(
                "input_nwb_inspected",
                path=str(resolved_input_nwb.resolve()),
                paired_sweep_count=inspection.get("paired_sweep_count"),
                recommended_sweep_numbers=inspection.get("recommended_sweep_numbers"),
                recommended_holdout_sweep_numbers=inspection.get("recommended_holdout_sweep_numbers"),
                inspection_path=str(inspection_path.resolve()),
            )
            selected_sweep_numbers = _resolve_selected_sweep_numbers(config, inspection)
            holdout_sweep_numbers = _resolve_holdout_sweep_numbers(config, inspection, selected_sweep_numbers)
            effective_current_scale = config.nwb_current_scale
            if config.nwb_current_scale_grid:
                logger.log(
                    "input_nwb_current_scale_calibration_started",
                    path=str(resolved_input_nwb.resolve()),
                    current_scale_grid=list(config.nwb_current_scale_grid),
                    selected_sweep_numbers=list(selected_sweep_numbers),
                    holdout_sweep_numbers=list(holdout_sweep_numbers),
                )
                calibration_fit = FitConfig(
                    population_size=min(4, config.fit.population_size),
                    refine_starts=min(1, config.fit.refine_starts),
                    coordinate_rounds=0,
                    gradient_steps=0,
                    learning_rate=config.fit.learning_rate,
                    bootstrap_fraction=config.fit.bootstrap_fraction,
                    ensemble_size=config.fit.ensemble_size,
                    heldout_weight=config.fit.heldout_weight,
                    enable_pruning=config.fit.enable_pruning,
                    pruning_activity_threshold=config.fit.pruning_activity_threshold,
                    pruning_score_tolerance=config.fit.pruning_score_tolerance,
                    complexity_penalty_base=config.fit.complexity_penalty_base,
                    evidence_complexity_discount=config.fit.evidence_complexity_discount,
                    seed=config.fit.seed,
                )
                calibration = calibrate_nwb_current_scale(
                    path=resolved_input_nwb,
                    sweep_numbers=selected_sweep_numbers,
                    holdout_sweep_numbers=holdout_sweep_numbers,
                    current_scale_grid=config.nwb_current_scale_grid,
                    downsample_factor=config.nwb_downsample_factor,
                    shortlist_size=config.shortlist_size,
                    top_k=config.top_k,
                    fit=calibration_fit,
                )
                calibration_path = manifests_dir / "input_nwb_current_scale_calibration.json"
                _write_json(calibration_path, calibration.to_dict())
                effective_current_scale = calibration.selected_current_scale
                manifests["nwb_current_scale_calibration"] = calibration.to_dict()
                logger.log(
                    "input_nwb_current_scale_calibration_completed",
                    selected_current_scale=effective_current_scale,
                    calibration_path=str(calibration_path.resolve()),
                )
            else:
                calibration_path = None
            dataset = nwb_adapter.load_dataset(
                resolved_input_nwb,
                holdout_protocol_ids=config.nwb_holdout_protocol_ids,
                sweep_numbers=config.nwb_sweep_numbers or None,
                max_sweeps=config.nwb_max_sweeps,
                downsample_factor=config.nwb_downsample_factor,
                current_scale=effective_current_scale,
                auto_holdout_count=config.nwb_auto_holdout_count,
            )
            datasets["input_nwb"] = _run_dataset_report(
                pipeline=pipeline,
                backend=backend,
                dataset=dataset,
                output_dir=reports_dir / "input_nwb",
                logger=logger,
                fit_config=config.fit,
                two_stage_config=_build_two_stage_config(config),
                run_bluepyopt_baseline=config.run_bluepyopt_baseline,
                bluepyopt_generations=config.bluepyopt_generations,
                bluepyopt_offspring_size=config.bluepyopt_offspring_size,
                source_meta={
                    "input_nwb": str(resolved_input_nwb.resolve()),
                    "holdout_protocol_ids": list(config.nwb_holdout_protocol_ids),
                    "input_nwb_inspection": str(inspection_path.resolve()),
                    "selected_sweep_numbers": list(dataset.metadata.get("selected_sweep_numbers", [])),
                    "nwb_downsample_factor": config.nwb_downsample_factor,
                    "nwb_current_scale": effective_current_scale,
                    "nwb_current_scale_calibration": str(calibration_path.resolve()) if calibration_path is not None else None,
                },
            )
            logger.log(
                "input_nwb_completed",
                path=str(resolved_input_nwb.resolve()),
                top_family=datasets["input_nwb"]["top_family"],
                holdout_loss=datasets["input_nwb"]["holdout_loss"],
                selected_sweep_numbers=list(dataset.metadata.get("selected_sweep_numbers", [])),
                nwb_current_scale=effective_current_scale,
            )
        except OptionalDependencyUnavailable as exc:
            datasets["input_nwb"] = {
                "status": "skipped",
                "reason": str(exc),
            }
            logger.log("input_nwb_skipped", path=str(resolved_input_nwb.resolve()), reason=str(exc))

    benchmarks_dir = run_dir / "benchmarks"
    benchmarks_dir.mkdir(parents=True, exist_ok=True)
    logger.log("benchmark_metrics_started")
    metrics = run_benchmark_metrics()
    metrics_path = benchmarks_dir / "latest-metrics.json"
    _write_json(metrics_path, metrics)
    benchmark_figures = save_benchmark_artifacts(metrics, metrics_path)
    logger.log(
        "benchmark_metrics_completed",
        path=str(metrics_path.resolve()),
        top1_accuracy=metrics.get("top1_accuracy"),
        mean_holdout_loss=metrics.get("mean_holdout_loss"),
    )

    if config.modeldb_query:
        manifests["modeldb"] = ModelDBClient().build_retrieval_manifest(config.modeldb_query, config.modeldb_limit)
        modeldb_path = manifests_dir / "modeldb_manifest.json"
        _write_json(modeldb_path, manifests["modeldb"])
        logger.log(
            "modeldb_manifest_saved",
            path=str(modeldb_path.resolve()),
            result_count=manifests["modeldb"].get("result_count", 0),
        )
    if config.allen_specimen_id is not None:
        manifests["allen"] = AllenCellTypesAdapter(manifest_path=config.allen_manifest_path).build_manifest(
            specimen_id=config.allen_specimen_id,
            model_id=config.allen_model_id,
        )
        allen_path = manifests_dir / "allen_manifest.json"
        _write_json(allen_path, manifests["allen"])
        logger.log("allen_manifest_saved", path=str(allen_path.resolve()))
    if config.neuron_bundle is not None:
        manifests["neuron_bundle"] = inspect_neuron_bundle(config.neuron_bundle).__dict__
        neuron_path = manifests_dir / "neuron_bundle.json"
        _write_json(neuron_path, manifests["neuron_bundle"])
        logger.log("neuron_bundle_saved", path=str(neuron_path.resolve()))

    summary = {
        "run_dir": str(run_dir.resolve()),
        "python_executable": sys.executable,
        "doctor_path": str(doctor_path.resolve()),
        "run_log": str(logger.log_path.resolve()),
        "events_log": str(logger.events_path.resolve()),
        "verification": verification,
        "benchmark_reports": benchmark_reports,
        "dataset_reports": datasets,
        "benchmark_metrics_path": str(metrics_path.resolve()),
        "benchmark_figures": benchmark_figures,
        "manifests": manifests,
    }
    summary_path = run_dir / "summary.json"
    _write_json(summary_path, summary)
    (run_dir / "summary.md").write_text(_render_summary_markdown(summary), encoding="utf-8")
    logger.log("complete_run_completed", summary_path=str(summary_path.resolve()))
    return summary


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(description="Run the full hh_family_inference workflow into a timestamped output directory.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs" / "complete")
    parser.add_argument("--benchmarks", nargs="+", default=["tonic_spiker", "adapting_spiker", "rebound_burster"])
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--input-json", type=Path, default=None)
    parser.add_argument("--input-nwb", type=Path, default=None)
    parser.add_argument("--nwb-holdout-protocol-id", dest="nwb_holdout_protocol_ids", action="append", default=[])
    parser.add_argument("--nwb-sweep-number", dest="nwb_sweep_numbers", type=int, action="append", default=[])
    parser.add_argument("--nwb-max-sweeps", type=int, default=4)
    parser.add_argument("--nwb-downsample-factor", type=int, default=10)
    parser.add_argument("--nwb-current-scale", type=float, default=1.0)
    parser.add_argument("--nwb-current-scale-grid", dest="nwb_current_scale_grid", type=float, action="append", default=[])
    parser.add_argument("--nwb-auto-holdout-count", type=int, default=1)
    parser.add_argument("--dandi-dandiset", type=str, default=None)
    parser.add_argument("--dandi-version", type=str, default="draft")
    parser.add_argument("--dandi-asset-path", type=str, default=None)
    parser.add_argument("--dandi-download-dir", type=Path, default=None)
    parser.add_argument("--dandi-max-size-bytes", type=int, default=50_000_000)
    parser.add_argument("--modeldb-query", type=str, default="pyramidal")
    parser.add_argument("--modeldb-limit", type=int, default=5)
    parser.add_argument("--allen-specimen-id", type=int, default=None)
    parser.add_argument("--allen-model-id", type=int, default=None)
    parser.add_argument("--allen-manifest-path", type=Path, default=Path("allen_manifest.json"))
    parser.add_argument("--neuron-bundle", type=Path, default=None)
    parser.add_argument("--population-size", type=int, default=6)
    parser.add_argument("--search-generations", type=int, default=2)
    parser.add_argument("--elite-fraction", type=float, default=0.5)
    parser.add_argument("--refine-starts", type=int, default=2)
    parser.add_argument("--coordinate-rounds", type=int, default=1)
    parser.add_argument("--gradient-steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--internal-validation-weight", type=float, default=0.75)
    parser.add_argument("--complexity-penalty-base", type=float, default=0.05)
    parser.add_argument("--evidence-complexity-discount", type=float, default=0.0)
    parser.add_argument("--shortlist-size", type=int, default=6)
    parser.add_argument("--retrieval-diversity-bonus", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--adaptive-refit-top-n", type=int, default=0)
    parser.add_argument("--adaptive-refit-score-tolerance", type=float, default=0.0)
    parser.add_argument("--adaptive-refit-population-size", type=int, default=None)
    parser.add_argument("--adaptive-refit-refine-starts", type=int, default=None)
    parser.add_argument("--adaptive-refit-coordinate-rounds", type=int, default=None)
    parser.add_argument("--enable-two-stage-templates", action="store_true")
    parser.add_argument("--two-stage-stage1-top-n", type=int, default=2)
    parser.add_argument("--two-stage-template-limit", type=int, default=4)
    parser.add_argument("--two-stage-top-k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--search-seed-offset", dest="search_seed_offsets", type=int, action="append", default=[])
    parser.add_argument("--run-bluepyopt-baseline", action="store_true")
    parser.add_argument("--bluepyopt-generations", type=int, default=6)
    parser.add_argument("--bluepyopt-offspring-size", type=int, default=12)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    config = CompleteRunConfig(
        output_root=args.output_root,
        benchmarks=tuple(args.benchmarks),
        fit=FitConfig(
            population_size=args.population_size,
            search_generations=args.search_generations,
            elite_fraction=args.elite_fraction,
            refine_starts=args.refine_starts,
            coordinate_rounds=args.coordinate_rounds,
            gradient_steps=args.gradient_steps,
            learning_rate=args.learning_rate,
            internal_validation_weight=args.internal_validation_weight,
            complexity_penalty_base=args.complexity_penalty_base,
            evidence_complexity_discount=args.evidence_complexity_discount,
            seed=args.seed,
            search_seed_offsets=tuple(args.search_seed_offsets),
        ),
        shortlist_size=args.shortlist_size,
        retrieval_diversity_bonus=args.retrieval_diversity_bonus,
        top_k=args.top_k,
        adaptive_refit_top_n=args.adaptive_refit_top_n,
        adaptive_refit_score_tolerance=args.adaptive_refit_score_tolerance,
        adaptive_refit_population_size=args.adaptive_refit_population_size,
        adaptive_refit_refine_starts=args.adaptive_refit_refine_starts,
        adaptive_refit_coordinate_rounds=args.adaptive_refit_coordinate_rounds,
        enable_two_stage_templates=args.enable_two_stage_templates,
        two_stage_stage1_top_n=args.two_stage_stage1_top_n,
        two_stage_template_limit=args.two_stage_template_limit,
        two_stage_top_k=args.two_stage_top_k,
        include_tests=not args.skip_tests,
        input_json=args.input_json,
        input_nwb=args.input_nwb,
        nwb_holdout_protocol_ids=tuple(args.nwb_holdout_protocol_ids),
        nwb_sweep_numbers=tuple(args.nwb_sweep_numbers),
        nwb_max_sweeps=args.nwb_max_sweeps,
        nwb_downsample_factor=args.nwb_downsample_factor,
        nwb_current_scale=args.nwb_current_scale,
        nwb_current_scale_grid=tuple(args.nwb_current_scale_grid),
        nwb_auto_holdout_count=args.nwb_auto_holdout_count,
        dandi_dandiset_id=args.dandi_dandiset,
        dandi_version=args.dandi_version,
        dandi_asset_path=args.dandi_asset_path,
        dandi_download_dir=args.dandi_download_dir,
        dandi_max_size_bytes=args.dandi_max_size_bytes,
        modeldb_query=args.modeldb_query,
        modeldb_limit=args.modeldb_limit,
        allen_specimen_id=args.allen_specimen_id,
        allen_model_id=args.allen_model_id,
        allen_manifest_path=args.allen_manifest_path,
        neuron_bundle=args.neuron_bundle,
        run_bluepyopt_baseline=args.run_bluepyopt_baseline,
        bluepyopt_generations=args.bluepyopt_generations,
        bluepyopt_offspring_size=args.bluepyopt_offspring_size,
    )
    summary = run_complete_workflow(config)
    print(json.dumps(summary, indent=2))
    return 0


def _create_run_dir(output_root: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_root / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _run_verification(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "pytest", "tests", "-q"]
    result = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    (output_dir / "stdout.log").write_text(result.stdout, encoding="utf-8")
    (output_dir / "stderr.log").write_text(result.stderr, encoding="utf-8")
    payload = {
        "command": command,
        "exit_code": result.returncode,
        "stdout_log": str((output_dir / "stdout.log").resolve()),
        "stderr_log": str((output_dir / "stderr.log").resolve()),
    }
    _write_json(output_dir / "verification.json", payload)
    if result.returncode != 0:
        raise RuntimeError("Verification failed during complete workflow setup.")
    return payload


def _run_dataset_report(
    *,
    pipeline: FamilyInferencePipeline,
    backend,
    dataset,
    output_dir: Path,
    logger: RunLogger,
    fit_config: FitConfig,
    two_stage_config: TwoStageTemplateConfig | None,
    run_bluepyopt_baseline: bool,
    bluepyopt_generations: int,
    bluepyopt_offspring_size: int,
    benchmark_meta: dict[str, Any] | None = None,
    source_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.log("dataset_report_started", dataset_id=dataset.cell_id, output_dir=str(output_dir.resolve()))
    report = pipeline.run(dataset)
    two_stage_report = None
    two_stage_json_path = None
    two_stage_markdown_path = None
    if two_stage_config is not None and report.ranked_families:
        logger.log(
            "two_stage_template_started",
            dataset_id=dataset.cell_id,
            stage1_top_family=report.ranked_families[0].motif_id,
            stage1_top_n=two_stage_config.stage1_top_n,
            template_limit=two_stage_config.template_limit,
        )
        two_stage_report = run_two_stage_template_followup(
            dataset,
            report,
            backend,
            two_stage_config,
            progress_callback=logger.log,
        )
        two_stage_json_path = output_dir / "two_stage_templates.json"
        two_stage_markdown_path = output_dir / "two_stage_templates.md"
        _write_json(two_stage_json_path, two_stage_report.to_dict())
        two_stage_markdown_path.write_text(render_two_stage_markdown(two_stage_report), encoding="utf-8")
        logger.log(
            "two_stage_template_completed",
            dataset_id=dataset.cell_id,
            json=str(two_stage_json_path.resolve()),
            markdown=str(two_stage_markdown_path.resolve()),
            top_template=(two_stage_report.ranked_templates[0].template_id if two_stage_report.ranked_templates else ""),
        )
    bluepyopt_baseline_result = None
    bluepyopt_baseline_path = None
    if run_bluepyopt_baseline and report.ranked_families:
        top_family = report.ranked_families[0]
        logger.log(
            "bluepyopt_baseline_started",
            dataset_id=dataset.cell_id,
            model_id=top_family.fitted_model.model_id,
            generations=bluepyopt_generations,
            offspring_size=bluepyopt_offspring_size,
        )
        baseline_adapter = BluePyOptBaselineAdapter()
        try:
            bluepyopt_baseline = baseline_adapter.run_baseline_with_backend(
                dataset,
                top_family.fitted_model,
                backend=backend,
                loss_weights=fit_config.loss_weights,
                generations=bluepyopt_generations,
                offspring_size=bluepyopt_offspring_size,
                seed=fit_config.seed,
            )
            bluepyopt_baseline_result = bluepyopt_baseline.to_dict()
            bluepyopt_baseline_result["delta_holdout_vs_pipeline"] = (
                bluepyopt_baseline_result["holdout_total_loss"] - top_family.holdout_total_loss
            )
            bluepyopt_baseline_path = output_dir / "bluepyopt_baseline.json"
            _write_json(bluepyopt_baseline_path, bluepyopt_baseline_result)
            logger.log(
                "bluepyopt_baseline_completed",
                dataset_id=dataset.cell_id,
                baseline_path=str(bluepyopt_baseline_path.resolve()),
                train_loss=bluepyopt_baseline_result["train_total_loss"],
                holdout_loss=bluepyopt_baseline_result["holdout_total_loss"],
            )
        except OptionalDependencyUnavailable as exc:
            bluepyopt_baseline_result = {"status": "skipped", "reason": str(exc)}
            logger.log("bluepyopt_baseline_skipped", dataset_id=dataset.cell_id, reason=str(exc))
    artifacts = save_report_artifacts(report, dataset, backend, output_dir / "artifacts")
    baseline_plan = dict(report.baseline_plan)
    bluepyopt_plan = dict(baseline_plan.get("bluepyopt", {}))
    if bluepyopt_baseline_result is not None:
        bluepyopt_plan["result"] = bluepyopt_baseline_result
    if bluepyopt_baseline_path is not None:
        bluepyopt_plan["result_path"] = str(bluepyopt_baseline_path.resolve())
    baseline_plan["bluepyopt"] = bluepyopt_plan
    metadata = {**report.metadata, "artifacts": artifacts}
    if two_stage_report is not None:
        metadata["two_stage_templates"] = {
            "json_path": str(two_stage_json_path.resolve()) if two_stage_json_path is not None else "",
            "markdown_path": str(two_stage_markdown_path.resolve()) if two_stage_markdown_path is not None else "",
            "summary": two_stage_report.to_dict(),
        }
    report = replace(report, baseline_plan=baseline_plan, metadata=metadata)
    payload = report.to_dict()
    if benchmark_meta is not None:
        payload["benchmark"] = benchmark_meta
    if source_meta is not None:
        payload.update(source_meta)
    json_path = output_dir / "report.json"
    markdown_path = output_dir / "report.md"
    split_path = output_dir / "dataset_split.json"
    _write_json(split_path, _dataset_split_payload(dataset))
    _write_json(json_path, payload)
    markdown_path.write_text(render_markdown_report(report), encoding="utf-8")
    top_family = report.ranked_families[0] if report.ranked_families else None
    result = {
        "dataset_id": report.dataset_id,
        "json": str(json_path.resolve()),
        "markdown": str(markdown_path.resolve()),
        "dataset_split": str(split_path.resolve()),
        "artifacts_dir": str((output_dir / "artifacts").resolve()),
        "top_family": top_family.motif_id if top_family is not None else "",
        "holdout_loss": top_family.holdout_total_loss if top_family is not None else None,
    }
    if bluepyopt_baseline_path is not None:
        result["bluepyopt_baseline"] = str(bluepyopt_baseline_path.resolve())
    if two_stage_json_path is not None:
        result["two_stage_templates"] = str(two_stage_json_path.resolve())
    logger.log(
        "dataset_report_completed",
        dataset_id=report.dataset_id,
        json=str(json_path.resolve()),
        markdown=str(markdown_path.resolve()),
        dataset_split=str(split_path.resolve()),
        top_family=result["top_family"],
        holdout_loss=result["holdout_loss"],
    )
    return result


def _dataset_split_payload(dataset) -> dict[str, Any]:
    def _serialize_sweep(sweep) -> dict[str, Any]:
        metadata = dict(sweep.protocol.metadata)
        recording_metadata = dict(sweep.metadata)
        return {
            "protocol_id": sweep.protocol.protocol_id,
            "holdout": sweep.protocol.holdout,
            "tags": list(sweep.protocol.tags),
            "dt_ms": sweep.protocol.dt_ms,
            "current_units": sweep.protocol.current_units,
            "recording_site": sweep.recording_site,
            "sweep_number": metadata.get("sweep_number"),
            "protocol_metadata": metadata,
            "recording_metadata": recording_metadata,
        }

    train = [_serialize_sweep(sweep) for sweep in dataset.training_sweeps() or dataset.sweeps]
    holdout = [_serialize_sweep(sweep) for sweep in dataset.holdout_sweeps()]
    return {
        "dataset_id": dataset.cell_id,
        "source": dataset.source,
        "total_sweeps": len(dataset.sweeps),
        "train_protocol_ids": [item["protocol_id"] for item in train],
        "holdout_protocol_ids": [item["protocol_id"] for item in holdout],
        "train_sweeps": train,
        "holdout_sweeps": holdout,
        "dataset_metadata": dict(dataset.metadata),
    }


def _resolve_selected_sweep_numbers(config: CompleteRunConfig, inspection: dict[str, Any]) -> tuple[int, ...]:
    if config.nwb_sweep_numbers:
        return tuple(int(item) for item in config.nwb_sweep_numbers)
    if config.nwb_max_sweeps is not None:
        return tuple(int(item) for item in inspection.get("recommended_sweep_numbers", ()))
    return tuple(int(item["sweep_number"]) for item in inspection.get("sweeps", ()))


def _resolve_holdout_sweep_numbers(
    config: CompleteRunConfig,
    inspection: dict[str, Any],
    selected_sweep_numbers: tuple[int, ...],
) -> tuple[int, ...]:
    resolved: list[int] = []
    for item in config.nwb_holdout_protocol_ids:
        text = str(item)
        if text.startswith("sweep_"):
            text = text.removeprefix("sweep_")
        try:
            value = int(text)
        except ValueError:
            continue
        if value in selected_sweep_numbers:
            resolved.append(value)
    if resolved:
        return tuple(sorted(set(resolved)))
    if config.nwb_auto_holdout_count > 0:
        recommended = [int(item) for item in inspection.get("recommended_holdout_sweep_numbers", ())]
        return tuple(item for item in recommended if item in selected_sweep_numbers)
    return ()


def _render_summary_markdown(summary: dict[str, Any]) -> str:
    lines = ["# Complete Run Summary", ""]
    lines.append(f"- Run directory: `{summary['run_dir']}`")
    lines.append(f"- Python executable: `{summary['python_executable']}`")
    lines.append(f"- Run log: `{summary['run_log']}`")
    lines.append(f"- Event log: `{summary['events_log']}`")
    verification = summary.get("verification")
    if verification is not None:
        lines.append(f"- Verification exit code: `{verification['exit_code']}`")
    lines.append("")
    lines.append("## Benchmark Reports")
    for item in summary.get("benchmark_reports", []):
        lines.append(f"- `{item['dataset_id']}` -> top family `{item['top_family']}` | hold-out `{item['holdout_loss']}`")
        lines.append(f"  report `{item['json']}` | split `{item['dataset_split']}`")
    if summary.get("dataset_reports"):
        lines.append("")
        lines.append("## Additional Datasets")
        for label, item in summary["dataset_reports"].items():
            if item.get("status") == "skipped":
                lines.append(f"- `{label}` skipped: {item['reason']}")
            else:
                lines.append(f"- `{label}` -> `{item['json']}` | split `{item['dataset_split']}`")
                if item.get("two_stage_templates"):
                    lines.append(f"  two-stage `{item['two_stage_templates']}`")
    if summary.get("manifests"):
        lines.append("")
        lines.append("## External Manifests")
        for label in summary["manifests"]:
            lines.append(f"- `{label}` saved")
    return "\n".join(lines) + "\n"


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
