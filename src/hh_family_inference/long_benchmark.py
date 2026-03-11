from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import statistics
import time
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .adapters import BluePyOptBaselineAdapter, DandiPublicClient, JsonDatasetAdapter, NWBAdapter, OptionalDependencyUnavailable
from .backends.torch_hh import TorchHHBackend
from .benchmarks import BenchmarkFactory
from .calibration import calibrate_nwb_current_scale
from .complete_run import CompleteRunConfig, _resolve_holdout_sweep_numbers, _resolve_selected_sweep_numbers
from .diagnostics import build_doctor_report
from .fitting import FitConfig
from .pipeline import FamilyInferencePipeline, PipelineConfig
from .presets import ROOT as PRESET_ROOT, load_complete_run_preset
from .reporting import render_markdown_report
from .visualization import save_report_artifacts


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class LongBenchmarkScenario:
    scenario_id: str
    label: str
    source_kind: str
    benchmark_name: str | None = None
    preset_path: Path | None = None
    expected_top_family: str | None = None
    compare_bluepyopt: bool = False
    seed_override: tuple[int, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class LongBenchmarkConfig:
    output_root: Path
    synthetic_seeds: tuple[int, ...]
    real_seeds: tuple[int, ...]
    scenarios: tuple[LongBenchmarkScenario, ...]
    include_bluepyopt_baseline: bool = True


def default_long_benchmark_scenarios() -> tuple[LongBenchmarkScenario, ...]:
    training_presets = ROOT / "training_presets"
    return (
        LongBenchmarkScenario(
            scenario_id="synthetic_tonic_spiker",
            label="Synthetic tonic spiker",
            source_kind="synthetic",
            benchmark_name="tonic_spiker",
            expected_top_family="classic_spiker",
            description="Tier-1 synthetic Na/K/leak spiker used as a retrieval and ranking sanity check.",
        ),
        LongBenchmarkScenario(
            scenario_id="synthetic_adapting_spiker",
            label="Synthetic adapting spiker",
            source_kind="synthetic",
            benchmark_name="adapting_spiker",
            expected_top_family="adapting_spiker",
            description="Tier-1 synthetic adapting spiker used to test motif discrimination under repeated seeds.",
        ),
        LongBenchmarkScenario(
            scenario_id="synthetic_rebound_burster",
            label="Synthetic rebound burster",
            source_kind="synthetic",
            benchmark_name="rebound_burster",
            expected_top_family="rebound_burster",
            description="Tier-2 synthetic rebound benchmark with a richer curated channel motif.",
        ),
        LongBenchmarkScenario(
            scenario_id="public_dandi_ready_cell",
            label="Public DANDI ready cell",
            source_kind="preset",
            preset_path=training_presets / "dandi_000570_sub-1029212302_ready.json",
            compare_bluepyopt=True,
            description="Pinned real public cell with a fixed train/test split and the current stable reduced-family preset.",
        ),
        LongBenchmarkScenario(
            scenario_id="public_dandi_hard_cell",
            label="Public DANDI hard cell",
            source_kind="preset",
            preset_path=training_presets / "dandi_000570_sub-665691251_adaptive_delay.json",
            seed_override=(0,),
            description="Harder real public cell used to test cross-cell stability and the delayed-spiker adaptive refit path.",
        ),
        LongBenchmarkScenario(
            scenario_id="public_dandi_scan_refresh_cell",
            label="Public DANDI scan refresh cell",
            source_kind="preset",
            preset_path=training_presets / "dandi_000570_sub-1029212302_scan_refresh.json",
            seed_override=(0,),
            description="Refreshed real benchmark for the original public ready cell using the latest scan-derived sweep panel.",
        ),
        LongBenchmarkScenario(
            scenario_id="public_dandi_top_scan_cell",
            label="Public DANDI top scan cell",
            source_kind="preset",
            preset_path=training_presets / "dandi_000570_sub-685740095_scan_ready.json",
            seed_override=(0,),
            description="Highest-priority real public cell from the local DANDI scan, promoted into the maintained benchmark panel.",
        ),
        LongBenchmarkScenario(
            scenario_id="public_dandi_fast_spiker_cell",
            label="Public DANDI fast spiker cell",
            source_kind="preset",
            preset_path=training_presets / "dandi_000570_sub-731978186_scan_ready.json",
            seed_override=(0,),
            description="Real public fast-spiking candidate used to test family ranking on a sharper-spiking public cell.",
        ),
        LongBenchmarkScenario(
            scenario_id="public_dandi_balanced_spiker_cell",
            label="Public DANDI balanced spiker cell",
            source_kind="preset",
            preset_path=training_presets / "dandi_000570_sub-643488707_scan_ready.json",
            seed_override=(0,),
            description="Real public spiking cell added from the scan panel to improve cross-cell benchmark diversity.",
        ),
    )


def run_long_benchmark(config: LongBenchmarkConfig) -> dict[str, Any]:
    run_dir = _create_run_dir(config.output_root)
    logger = _LongBenchmarkLogger(run_dir / "run.log", run_dir / "events.jsonl")
    logger.log(
        "long_benchmark_started",
        synthetic_seeds=list(config.synthetic_seeds),
        real_seeds=list(config.real_seeds),
        scenarios=[scenario.scenario_id for scenario in config.scenarios],
    )

    doctor = build_doctor_report(ROOT)
    _write_json(run_dir / "doctor.json", doctor)
    architecture_path = ROOT / "architecture.md"
    if architecture_path.exists():
        (run_dir / "architecture_snapshot.md").write_text(architecture_path.read_text(encoding="utf-8"), encoding="utf-8")

    scenarios_payload = []
    run_records: list[dict[str, Any]] = []
    family_records: list[dict[str, Any]] = []
    leakage_audits: list[dict[str, Any]] = []

    for scenario in config.scenarios:
        scenario_dir = run_dir / "cases" / scenario.scenario_id
        seeds = scenario.seed_override or (config.synthetic_seeds if scenario.source_kind == "synthetic" else config.real_seeds)
        scenarios_payload.append(
            {
                "scenario_id": scenario.scenario_id,
                "label": scenario.label,
                "source_kind": scenario.source_kind,
                "description": scenario.description,
                "seeds": list(seeds),
            }
        )
        logger.log("scenario_started", scenario_id=scenario.scenario_id, seeds=list(seeds))
        for seed in seeds:
            seed_dir = scenario_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            logger.log("scenario_seed_started", scenario_id=scenario.scenario_id, seed=seed)
            record, families, leakage = _run_single_scenario_seed(
                scenario=scenario,
                seed=seed,
                output_dir=seed_dir,
                logger=logger,
                include_bluepyopt_baseline=config.include_bluepyopt_baseline,
            )
            run_records.append(record)
            family_records.extend(families)
            leakage_audits.append(leakage)
            logger.log(
                "scenario_seed_completed",
                scenario_id=scenario.scenario_id,
                seed=seed,
                top_family=record.get("top_family"),
                holdout_loss=record.get("holdout_loss"),
                leakage_passed=record.get("leakage_passed"),
            )

    scenario_summaries = _summarize_runs(run_records)
    overall_summary = _summarize_overall(run_records, leakage_audits)
    flat_metrics = _flatten_metrics(scenario_summaries, overall_summary)

    _write_json(run_dir / "benchmark_plan.json", {"scenarios": scenarios_payload})
    _write_json(run_dir / "scenario_summaries.json", scenario_summaries)
    _write_json(run_dir / "overall_summary.json", overall_summary)
    _write_json(run_dir / "flat_metrics.json", flat_metrics)
    _write_json(run_dir / "leakage_audit.json", {"overall": overall_summary["leakage"], "runs": leakage_audits})
    _write_jsonl(run_dir / "raw_runs.jsonl", run_records)
    _write_jsonl(run_dir / "family_records.jsonl", family_records)
    _write_csv(run_dir / "run_table.csv", run_records)
    _write_csv(run_dir / "family_table.csv", family_records)
    figures = _save_long_benchmark_figures(run_records, scenario_summaries, run_dir / "figures")

    summary = {
        "run_dir": str(run_dir.resolve()),
        "doctor_path": str((run_dir / "doctor.json").resolve()),
        "architecture_snapshot": str((run_dir / "architecture_snapshot.md").resolve()) if architecture_path.exists() else None,
        "run_log": str((run_dir / "run.log").resolve()),
        "events_log": str((run_dir / "events.jsonl").resolve()),
        "run_table": str((run_dir / "run_table.csv").resolve()),
        "family_table": str((run_dir / "family_table.csv").resolve()),
        "flat_metrics": str((run_dir / "flat_metrics.json").resolve()),
        "scenario_summaries": str((run_dir / "scenario_summaries.json").resolve()),
        "overall_summary": str((run_dir / "overall_summary.json").resolve()),
        "leakage_audit": str((run_dir / "leakage_audit.json").resolve()),
        "figures": figures,
    }
    _write_json(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(
        _render_long_benchmark_markdown(summary, scenario_summaries, overall_summary),
        encoding="utf-8",
    )
    logger.log("long_benchmark_completed", summary_path=str((run_dir / "summary.json").resolve()))
    return summary


def _run_single_scenario_seed(
    *,
    scenario: LongBenchmarkScenario,
    seed: int,
    output_dir: Path,
    logger: "_LongBenchmarkLogger",
    include_bluepyopt_baseline: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    backend = TorchHHBackend()
    dataset, pipeline_config, source_meta, benchmark_meta = _load_scenario_dataset(
        scenario=scenario,
        seed=seed,
        output_dir=output_dir,
    )
    pipeline = FamilyInferencePipeline(backend, pipeline_config, progress_callback=logger.log)

    pipeline_start = time.perf_counter()
    report = pipeline.run(dataset)
    pipeline_runtime_s = time.perf_counter() - pipeline_start

    baseline_result = None
    baseline_runtime_s = 0.0
    if include_bluepyopt_baseline and scenario.compare_bluepyopt and seed == 0 and report.ranked_families:
        top_family = report.ranked_families[0]
        baseline_adapter = BluePyOptBaselineAdapter()
        logger.log(
            "bluepyopt_baseline_started",
            scenario_id=scenario.scenario_id,
            seed=seed,
            model_id=top_family.fitted_model.model_id,
        )
        try:
            baseline_start = time.perf_counter()
            baseline = baseline_adapter.run_baseline_with_backend(
                dataset,
                top_family.fitted_model,
                backend=backend,
                loss_weights=pipeline_config.fit.loss_weights,
                generations=6,
                offspring_size=12,
                seed=seed,
            )
            baseline_runtime_s = time.perf_counter() - baseline_start
            baseline_result = baseline.to_dict()
            baseline_result["delta_holdout_vs_pipeline"] = baseline_result["holdout_total_loss"] - top_family.holdout_total_loss
            _write_json(output_dir / "bluepyopt_baseline.json", baseline_result)
            logger.log(
                "bluepyopt_baseline_completed",
                scenario_id=scenario.scenario_id,
                seed=seed,
                holdout_loss=baseline_result["holdout_total_loss"],
            )
        except OptionalDependencyUnavailable as exc:
            baseline_result = {"status": "skipped", "reason": str(exc)}
            logger.log("bluepyopt_baseline_skipped", scenario_id=scenario.scenario_id, seed=seed, reason=str(exc))

    artifacts = save_report_artifacts(report, dataset, backend, output_dir / "artifacts")
    baseline_plan = dict(report.baseline_plan)
    bluepyopt_plan = dict(baseline_plan.get("bluepyopt", {}))
    if baseline_result is not None:
        bluepyopt_plan["result"] = baseline_result
        if (output_dir / "bluepyopt_baseline.json").exists():
            bluepyopt_plan["result_path"] = str((output_dir / "bluepyopt_baseline.json").resolve())
    baseline_plan["bluepyopt"] = bluepyopt_plan
    report = replace(report, baseline_plan=baseline_plan, metadata={**report.metadata, "artifacts": artifacts})
    payload = report.to_dict()
    payload["benchmark_meta"] = benchmark_meta
    payload["source_meta"] = source_meta
    _write_json(output_dir / "report.json", payload)
    (output_dir / "report.md").write_text(render_markdown_report(report), encoding="utf-8")

    split_payload = _dataset_split_payload(dataset)
    _write_json(output_dir / "dataset_split.json", split_payload)
    leakage = audit_report_leakage(report_payload=payload, split_payload=split_payload)
    leakage.update({"scenario_id": scenario.scenario_id, "seed": seed, "dataset_id": dataset.cell_id})

    top_family = payload["ranked_families"][0] if payload["ranked_families"] else {}
    second_family = payload["ranked_families"][1] if len(payload["ranked_families"]) > 1 else None
    family_assessment = payload.get("family_assessments", {}).get(str(top_family.get("rank", 1))) or payload.get("family_assessments", {}).get(top_family.get("rank", 1), {})
    if not family_assessment:
        family_assessment = {}
    record = {
        "scenario_id": scenario.scenario_id,
        "scenario_label": scenario.label,
        "source_kind": scenario.source_kind,
        "seed": seed,
        "dataset_id": dataset.cell_id,
        "expected_top_family": scenario.expected_top_family or "",
        "top_family": top_family.get("motif_id", ""),
        "top1_correct": float(top_family.get("motif_id") == scenario.expected_top_family) if scenario.expected_top_family else None,
        "train_loss": top_family.get("train_total_loss"),
        "holdout_loss": top_family.get("holdout_total_loss"),
        "generalization_gap": top_family.get("generalization_gap"),
        "top2_holdout_margin": (
            (second_family.get("holdout_total_loss", 0.0) - top_family.get("holdout_total_loss", 0.0))
            if second_family is not None and top_family
            else None
        ),
        "confidence_label": family_assessment.get("confidence_label", ""),
        "confidence_score": family_assessment.get("support_score"),
        "protocol_adequacy": payload.get("protocol_assessment", {}).get("adequacy_score"),
        "train_sweeps": len(split_payload["train_sweeps"]),
        "holdout_sweeps": len(split_payload["holdout_sweeps"]),
        "train_protocol_ids": split_payload["train_protocol_ids"],
        "holdout_protocol_ids": split_payload["holdout_protocol_ids"],
        "selection_scope": payload.get("metadata", {}).get("selection_scope"),
        "selection_protocol_ids": payload.get("metadata", {}).get("selection_protocol_ids", ()),
        "shortlist_size": pipeline_config.shortlist_size,
        "retrieval_diversity_bonus": pipeline_config.retrieval_diversity_bonus,
        "adaptive_refit_top_n": (
            None if pipeline_config.escalation is None else pipeline_config.escalation.top_n
        ),
        "pipeline_runtime_s": round(pipeline_runtime_s, 6),
        "bluepyopt_runtime_s": round(baseline_runtime_s, 6),
        "bluepyopt_holdout_loss": None if baseline_result is None or baseline_result.get("status") == "skipped" else baseline_result.get("holdout_total_loss"),
        "bluepyopt_delta_holdout": None if baseline_result is None or baseline_result.get("status") == "skipped" else baseline_result.get("delta_holdout_vs_pipeline"),
        "leakage_passed": leakage["passed"],
        "leakage_findings": leakage["findings"],
        "report_json": str((output_dir / "report.json").resolve()),
        "report_markdown": str((output_dir / "report.md").resolve()),
        "dataset_split_json": str((output_dir / "dataset_split.json").resolve()),
        "artifacts_dir": str((output_dir / "artifacts").resolve()),
    }
    family_records = _family_records_from_payload(payload, scenario, seed)
    return record, family_records, leakage


def _load_scenario_dataset(
    *,
    scenario: LongBenchmarkScenario,
    seed: int,
    output_dir: Path,
) -> tuple[Any, PipelineConfig, dict[str, Any], dict[str, Any]]:
    backend = TorchHHBackend()
    if scenario.source_kind == "synthetic":
        case = BenchmarkFactory().build(str(scenario.benchmark_name), backend)
        fit = FitConfig(population_size=4, refine_starts=2, coordinate_rounds=1, gradient_steps=0, seed=seed)
        pipeline_config = PipelineConfig(shortlist_size=6, top_k=3, fit=fit)
        return (
            case.dataset,
            pipeline_config,
            {"benchmark_name": case.name, "benchmark_description": case.description},
            {
                "name": case.name,
                "description": case.description,
                "ground_truth_motif_id": case.ground_truth_motif_id,
                "ground_truth_parameters": case.ground_truth_parameters,
            },
        )

    if scenario.preset_path is None:
        raise ValueError(f"Preset scenario '{scenario.scenario_id}' does not define a preset_path.")
    preset_payload = json.loads(scenario.preset_path.read_text(encoding="utf-8"))
    config = load_complete_run_preset(scenario.preset_path)
    fit = replace(config.fit, seed=seed)
    pipeline_config = PipelineConfig(
        shortlist_size=config.shortlist_size,
        retrieval_diversity_bonus=config.retrieval_diversity_bonus,
        top_k=config.top_k,
        fit=fit,
        escalation=_build_preset_escalation(config, seed),
    )
    dataset, manifests = _load_dataset_from_preset(config)
    _write_json(output_dir / "source_manifest.json", manifests)
    source_meta = {
        "preset_path": str(scenario.preset_path.resolve()),
        "preset_name": preset_payload.get("name", scenario.preset_path.stem),
        "preset_description": preset_payload.get("description", ""),
        "shortlist_size": config.shortlist_size,
        "retrieval_diversity_bonus": config.retrieval_diversity_bonus,
        "adaptive_refit_top_n": config.adaptive_refit_top_n,
        "source_manifest": str((output_dir / "source_manifest.json").resolve()),
    }
    return dataset, pipeline_config, source_meta, {"name": preset_payload.get("name", scenario.preset_path.stem)}


def _build_preset_escalation(config: CompleteRunConfig, seed: int):
    from .complete_run import _build_escalation_config

    escalation = _build_escalation_config(config)
    if escalation is None:
        return None
    return replace(escalation, fit=replace(escalation.fit, seed=seed))


def _load_dataset_from_preset(config: CompleteRunConfig) -> tuple[Any, dict[str, Any]]:
    manifests: dict[str, Any] = {}
    resolved_input_nwb = config.input_nwb
    if resolved_input_nwb is None and config.dandi_dandiset_id:
        client = DandiPublicClient()
        dandi_manifest = client.build_download_manifest(
            config.dandi_dandiset_id,
            config.dandi_version,
            path=config.dandi_asset_path,
            max_size_bytes=config.dandi_max_size_bytes,
        )
        download_root = config.dandi_download_dir or (PRESET_ROOT / "real_data" / f"dandi_{config.dandi_dandiset_id}")
        local_nwb_path = download_root / config.dandi_version / Path(str(dandi_manifest["path"]))
        resolved_input_nwb = client.download_asset(
            str(dandi_manifest["asset_id"]),
            local_nwb_path,
            expected_size=int(dandi_manifest["size"]),
        )
        dandi_manifest["local_path"] = str(resolved_input_nwb.resolve())
        manifests["dandi"] = dandi_manifest

    if resolved_input_nwb is not None:
        adapter = NWBAdapter()
        inspection = adapter.inspect_dataset(resolved_input_nwb, max_sweeps=config.nwb_max_sweeps)
        manifests["input_nwb_inspection"] = inspection
        selected_sweep_numbers = _resolve_selected_sweep_numbers(config, inspection)
        holdout_sweep_numbers = _resolve_holdout_sweep_numbers(config, inspection, selected_sweep_numbers)
        effective_current_scale = config.nwb_current_scale
        if config.nwb_current_scale_grid:
            calibration_fit = FitConfig(
                population_size=min(4, config.fit.population_size),
                refine_starts=min(1, config.fit.refine_starts),
                coordinate_rounds=0,
                gradient_steps=0,
                learning_rate=config.fit.learning_rate,
                bootstrap_fraction=config.fit.bootstrap_fraction,
                ensemble_size=config.fit.ensemble_size,
                heldout_weight=config.fit.heldout_weight,
                internal_validation_weight=config.fit.internal_validation_weight,
                loss_weights=config.fit.loss_weights,
                enable_pruning=config.fit.enable_pruning,
                pruning_activity_threshold=config.fit.pruning_activity_threshold,
                pruning_score_tolerance=config.fit.pruning_score_tolerance,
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
            effective_current_scale = calibration.selected_current_scale
            manifests["nwb_current_scale_calibration"] = calibration.to_dict()
        dataset = adapter.load_dataset(
            resolved_input_nwb,
            holdout_protocol_ids=config.nwb_holdout_protocol_ids,
            sweep_numbers=config.nwb_sweep_numbers or None,
            max_sweeps=config.nwb_max_sweeps,
            downsample_factor=config.nwb_downsample_factor,
            current_scale=effective_current_scale,
            auto_holdout_count=config.nwb_auto_holdout_count,
        )
        manifests["dataset_source"] = {
            "input_nwb": str(resolved_input_nwb.resolve()),
            "selected_sweep_numbers": list(dataset.metadata.get("selected_sweep_numbers", [])),
            "holdout_protocol_ids": list(config.nwb_holdout_protocol_ids),
            "nwb_downsample_factor": config.nwb_downsample_factor,
            "nwb_current_scale": effective_current_scale,
        }
        return dataset, manifests

    if config.input_json is not None:
        dataset = JsonDatasetAdapter().load_dataset(config.input_json)
        manifests["dataset_source"] = {"input_json": str(config.input_json.resolve())}
        return dataset, manifests

    raise ValueError("Preset does not define an executable dataset source.")


def audit_report_leakage(*, report_payload: Mapping[str, Any], split_payload: Mapping[str, Any]) -> dict[str, Any]:
    metadata = dict(report_payload.get("metadata", {}))
    protocol_assessment = dict(report_payload.get("protocol_assessment", {}))
    train_protocol_ids = tuple(str(item) for item in split_payload.get("train_protocol_ids", ()))
    holdout_protocol_ids = tuple(str(item) for item in split_payload.get("holdout_protocol_ids", ()))
    selection_protocol_ids = tuple(str(item) for item in metadata.get("selection_protocol_ids", ()))
    findings: list[str] = []
    checks = {
        "selection_scope_training_only": metadata.get("selection_scope") == "training_only",
        "train_holdout_disjoint": set(train_protocol_ids).isdisjoint(holdout_protocol_ids),
        "selection_subset_of_train": set(selection_protocol_ids).issubset(train_protocol_ids),
        "selection_excludes_holdout": set(selection_protocol_ids).isdisjoint(holdout_protocol_ids),
        "split_counts_match": len(train_protocol_ids) + len(holdout_protocol_ids) == int(split_payload.get("total_sweeps", 0)),
        "external_holdout_present": len(holdout_protocol_ids) > 0,
        "report_marks_holdout": bool(protocol_assessment.get("has_holdout", False)) == (len(holdout_protocol_ids) > 0),
    }
    for check_name, passed in checks.items():
        if not passed:
            findings.append(check_name)

    source_meta = report_payload.get("source_meta", {})
    source_manifest_path = source_meta.get("source_manifest")
    if source_manifest_path:
        path = Path(str(source_manifest_path))
        if path.exists():
            manifest = json.loads(path.read_text(encoding="utf-8"))
            calibration = manifest.get("nwb_current_scale_calibration")
            if isinstance(calibration, dict):
                calibration_train = {int(item) for item in calibration.get("training_sweep_numbers", ())}
                calibration_holdout = {int(item) for item in calibration.get("holdout_sweep_numbers", ())}
                checks["calibration_disjoint_from_external_holdout"] = calibration_train.isdisjoint(calibration_holdout)
                if not checks["calibration_disjoint_from_external_holdout"]:
                    findings.append("calibration_disjoint_from_external_holdout")

    return {
        "passed": not findings,
        "findings": findings,
        "checks": checks,
        "train_protocol_ids": train_protocol_ids,
        "holdout_protocol_ids": holdout_protocol_ids,
        "selection_protocol_ids": selection_protocol_ids,
    }


def _family_records_from_payload(payload: Mapping[str, Any], scenario: LongBenchmarkScenario, seed: int) -> list[dict[str, Any]]:
    family_assessments = payload.get("family_assessments", {})
    records: list[dict[str, Any]] = []
    for family in payload.get("ranked_families", ()):
        rank = family.get("rank")
        assessment = family_assessments.get(str(rank)) or family_assessments.get(rank, {})
        records.append(
            {
                "scenario_id": scenario.scenario_id,
                "scenario_label": scenario.label,
                "seed": seed,
                "dataset_id": payload.get("dataset_id"),
                "rank": rank,
                "motif_id": family.get("motif_id"),
                "train_loss": family.get("train_total_loss"),
                "holdout_loss": family.get("holdout_total_loss"),
                "generalization_gap": family.get("generalization_gap"),
                "retrieval_score": family.get("retrieval_score"),
                "ranking_score": family.get("metrics", {}).get("ranking_score"),
                "support_score": assessment.get("support_score"),
                "confidence_label": assessment.get("confidence_label", ""),
                "retained_channel_count": len(family.get("retained_channels", ())),
                "pruned_channel_count": len(family.get("pruned_channels", ())),
                "weakly_constrained_count": len(family.get("weakly_constrained_parameters", ())),
            }
        )
    return records


def _summarize_runs(run_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in run_records:
        grouped[str(record["scenario_id"])].append(record)
    summaries: dict[str, Any] = {}
    for scenario_id, items in grouped.items():
        holdouts = [float(item["holdout_loss"]) for item in items if item.get("holdout_loss") is not None]
        trains = [float(item["train_loss"]) for item in items if item.get("train_loss") is not None]
        runtimes = [float(item["pipeline_runtime_s"]) for item in items if item.get("pipeline_runtime_s") is not None]
        confidences = [float(item["confidence_score"]) for item in items if item.get("confidence_score") is not None]
        adequacy = [float(item["protocol_adequacy"]) for item in items if item.get("protocol_adequacy") is not None]
        generalization = [float(item["generalization_gap"]) for item in items if item.get("generalization_gap") is not None]
        top_family_counts = Counter(str(item.get("top_family", "")) for item in items)
        leakage_passes = sum(1 for item in items if item.get("leakage_passed"))
        bluepyopt_deltas = [
            float(item["bluepyopt_delta_holdout"])
            for item in items
            if item.get("bluepyopt_delta_holdout") is not None
        ]
        top1 = [float(item["top1_correct"]) for item in items if item.get("top1_correct") is not None]
        summaries[scenario_id] = {
            "scenario_id": scenario_id,
            "label": items[0]["scenario_label"],
            "source_kind": items[0]["source_kind"],
            "run_count": len(items),
            "dataset_ids": sorted({str(item["dataset_id"]) for item in items}),
            "mean_holdout_loss": _mean(holdouts),
            "std_holdout_loss": _std(holdouts),
            "min_holdout_loss": min(holdouts) if holdouts else None,
            "max_holdout_loss": max(holdouts) if holdouts else None,
            "mean_train_loss": _mean(trains),
            "mean_generalization_gap": _mean(generalization),
            "mean_confidence_score": _mean(confidences),
            "mean_protocol_adequacy": _mean(adequacy),
            "mean_pipeline_runtime_s": _mean(runtimes),
            "total_pipeline_runtime_s": round(sum(runtimes), 6),
            "top_family_counts": dict(top_family_counts),
            "modal_top_family": top_family_counts.most_common(1)[0][0] if top_family_counts else "",
            "leakage_pass_rate": leakage_passes / max(1, len(items)),
            "top1_accuracy": _mean(top1),
            "bluepyopt_delta_holdout_mean": _mean(bluepyopt_deltas),
            "records": [dict(item) for item in items],
        }
    return summaries


def _summarize_overall(run_records: Sequence[Mapping[str, Any]], leakage_audits: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    synthetic_records = [item for item in run_records if item.get("source_kind") == "synthetic"]
    real_records = [item for item in run_records if item.get("source_kind") != "synthetic"]
    return {
        "run_count": len(run_records),
        "synthetic": {
            "run_count": len(synthetic_records),
            "top1_accuracy": _mean([float(item["top1_correct"]) for item in synthetic_records if item.get("top1_correct") is not None]),
            "mean_holdout_loss": _mean([float(item["holdout_loss"]) for item in synthetic_records if item.get("holdout_loss") is not None]),
        },
        "real": {
            "run_count": len(real_records),
            "mean_holdout_loss": _mean([float(item["holdout_loss"]) for item in real_records if item.get("holdout_loss") is not None]),
            "min_holdout_loss": min((float(item["holdout_loss"]) for item in real_records if item.get("holdout_loss") is not None), default=None),
            "max_holdout_loss": max((float(item["holdout_loss"]) for item in real_records if item.get("holdout_loss") is not None), default=None),
            "mean_confidence_score": _mean([float(item["confidence_score"]) for item in real_records if item.get("confidence_score") is not None]),
        },
        "leakage": {
            "passed": all(bool(item.get("passed")) for item in leakage_audits),
            "pass_rate": _mean([1.0 if item.get("passed") else 0.0 for item in leakage_audits]),
            "failed_run_count": sum(1 for item in leakage_audits if not item.get("passed")),
        },
        "total_pipeline_runtime_s": round(
            sum(float(item["pipeline_runtime_s"]) for item in run_records if item.get("pipeline_runtime_s") is not None),
            6,
        ),
    }


def _flatten_metrics(scenario_summaries: Mapping[str, Any], overall_summary: Mapping[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for scenario_id, summary in scenario_summaries.items():
        if summary.get("mean_holdout_loss") is not None:
            metrics[f"scenario.{scenario_id}.mean_holdout_loss"] = round(float(summary["mean_holdout_loss"]), 6)
        if summary.get("std_holdout_loss") is not None:
            metrics[f"scenario.{scenario_id}.std_holdout_loss"] = round(float(summary["std_holdout_loss"]), 6)
        if summary.get("mean_train_loss") is not None:
            metrics[f"scenario.{scenario_id}.mean_train_loss"] = round(float(summary["mean_train_loss"]), 6)
        if summary.get("mean_generalization_gap") is not None:
            metrics[f"scenario.{scenario_id}.mean_generalization_gap"] = round(float(summary["mean_generalization_gap"]), 6)
        if summary.get("mean_confidence_score") is not None:
            metrics[f"scenario.{scenario_id}.mean_confidence_score"] = round(float(summary["mean_confidence_score"]), 6)
        if summary.get("mean_protocol_adequacy") is not None:
            metrics[f"scenario.{scenario_id}.mean_protocol_adequacy"] = round(float(summary["mean_protocol_adequacy"]), 6)
        if summary.get("mean_pipeline_runtime_s") is not None:
            metrics[f"scenario.{scenario_id}.mean_pipeline_runtime_s"] = round(float(summary["mean_pipeline_runtime_s"]), 6)
        if summary.get("top1_accuracy") is not None:
            metrics[f"scenario.{scenario_id}.top1_accuracy"] = round(float(summary["top1_accuracy"]), 6)
        if summary.get("leakage_pass_rate") is not None:
            metrics[f"scenario.{scenario_id}.leakage_pass_rate"] = round(float(summary["leakage_pass_rate"]), 6)
        if summary.get("bluepyopt_delta_holdout_mean") is not None:
            metrics[f"scenario.{scenario_id}.bluepyopt_delta_holdout_mean"] = round(float(summary["bluepyopt_delta_holdout_mean"]), 6)
    synthetic = overall_summary.get("synthetic", {})
    real = overall_summary.get("real", {})
    leakage = overall_summary.get("leakage", {})
    if synthetic.get("top1_accuracy") is not None:
        metrics["overall.synthetic.top1_accuracy"] = round(float(synthetic["top1_accuracy"]), 6)
    if synthetic.get("mean_holdout_loss") is not None:
        metrics["overall.synthetic.mean_holdout_loss"] = round(float(synthetic["mean_holdout_loss"]), 6)
    if real.get("mean_holdout_loss") is not None:
        metrics["overall.real.mean_holdout_loss"] = round(float(real["mean_holdout_loss"]), 6)
    if real.get("mean_confidence_score") is not None:
        metrics["overall.real.mean_confidence_score"] = round(float(real["mean_confidence_score"]), 6)
    if leakage.get("pass_rate") is not None:
        metrics["overall.leakage.pass_rate"] = round(float(leakage["pass_rate"]), 6)
    metrics["overall.total_pipeline_runtime_s"] = round(float(overall_summary.get("total_pipeline_runtime_s", 0.0)), 6)
    metrics["overall.run_count"] = float(overall_summary.get("run_count", 0))
    return metrics


def _save_long_benchmark_figures(
    run_records: Sequence[Mapping[str, Any]],
    scenario_summaries: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures: dict[str, str] = {}
    labels = [summary["label"] for summary in scenario_summaries.values()]
    holdout_means = [summary["mean_holdout_loss"] or 0.0 for summary in scenario_summaries.values()]
    holdout_stds = [summary["std_holdout_loss"] or 0.0 for summary in scenario_summaries.values()]
    if labels:
        fig, axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
        x = list(range(len(labels)))
        axis.bar(x, holdout_means, yerr=holdout_stds, color="#4c72b0", capsize=4)
        axis.set_title("Mean Hold-out Loss by Scenario")
        axis.set_ylabel("Loss")
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=20, ha="right")
        holdout_path = output_dir / "mean_holdout_loss.png"
        fig.savefig(holdout_path, dpi=160)
        plt.close(fig)
        figures["mean_holdout_loss"] = str(holdout_path.resolve())

        fig, axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
        for index, (scenario_id, summary) in enumerate(scenario_summaries.items()):
            items = [item for item in run_records if item["scenario_id"] == scenario_id]
            ys = [float(item["holdout_loss"]) for item in items if item.get("holdout_loss") is not None]
            xs = [index] * len(ys)
            colors = ["#55a868" if item.get("leakage_passed") else "#c44e52" for item in items if item.get("holdout_loss") is not None]
            axis.scatter(xs, ys, color=colors, alpha=0.85, label=summary["label"] if index == 0 else None)
        axis.set_title("Per-seed Hold-out Loss Spread")
        axis.set_ylabel("Loss")
        axis.set_xticks(list(range(len(labels))))
        axis.set_xticklabels(labels, rotation=20, ha="right")
        spread_path = output_dir / "per_seed_holdout_spread.png"
        fig.savefig(spread_path, dpi=160)
        plt.close(fig)
        figures["per_seed_holdout_spread"] = str(spread_path.resolve())

        fig, axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
        accuracy_values = [summary.get("top1_accuracy") if summary.get("top1_accuracy") is not None else 0.0 for summary in scenario_summaries.values()]
        axis.bar(list(range(len(labels))), accuracy_values, color="#8172b3")
        axis.set_ylim(0.0, 1.05)
        axis.set_title("Scenario Accuracy or Match Rate")
        axis.set_ylabel("Fraction")
        axis.set_xticks(list(range(len(labels))))
        axis.set_xticklabels(labels, rotation=20, ha="right")
        accuracy_path = output_dir / "scenario_accuracy.png"
        fig.savefig(accuracy_path, dpi=160)
        plt.close(fig)
        figures["scenario_accuracy"] = str(accuracy_path.resolve())
    return figures


def _render_long_benchmark_markdown(
    summary: Mapping[str, Any],
    scenario_summaries: Mapping[str, Any],
    overall_summary: Mapping[str, Any],
) -> str:
    def _fmt(value: Any, digits: int = 4) -> str:
        if value is None:
            return "n/a"
        return f"{float(value):.{digits}f}"

    lines = ["# Long Benchmark Summary", ""]
    lines.append(f"- Run directory: `{summary['run_dir']}`")
    lines.append(f"- Run table: `{summary['run_table']}`")
    lines.append(f"- Family table: `{summary['family_table']}`")
    lines.append(f"- Flat metrics: `{summary['flat_metrics']}`")
    lines.append(f"- Leakage audit: `{summary['leakage_audit']}`")
    lines.append("")
    lines.append("## Overall")
    lines.append(f"- Total runs: `{overall_summary['run_count']}`")
    lines.append(f"- Synthetic top-1 accuracy: `{_fmt(overall_summary['synthetic']['top1_accuracy'])}`")
    lines.append(f"- Mean real hold-out loss: `{_fmt(overall_summary['real']['mean_holdout_loss'])}`")
    lines.append(f"- Leakage pass rate: `{_fmt(overall_summary['leakage']['pass_rate'])}`")
    lines.append(f"- Total pipeline runtime: `{_fmt(overall_summary['total_pipeline_runtime_s'], 2)}s`")
    lines.append("")
    lines.append("## Scenario Summaries")
    for scenario_id, item in scenario_summaries.items():
        lines.append(
            f"- `{item['label']}` (`{scenario_id}`): mean hold-out `{_fmt(item['mean_holdout_loss'])}` | std `{_fmt(item['std_holdout_loss'])}` | modal top family `{item['modal_top_family']}` | leakage `{_fmt(item['leakage_pass_rate'], 2)}`"
        )
        if item.get("top1_accuracy") is not None:
            lines.append(f"  - Match rate: `{_fmt(item['top1_accuracy'])}`")
        if item.get("bluepyopt_delta_holdout_mean") is not None:
            lines.append(f"  - BluePyOpt delta vs pipeline hold-out: `{_fmt(item['bluepyopt_delta_holdout_mean'])}`")
    lines.append("")
    lines.append("## Figures")
    for figure_id, path in summary.get("figures", {}).items():
        lines.append(f"- `{figure_id}` -> `{path}`")
    return "\n".join(lines) + "\n"


def _dataset_split_payload(dataset) -> dict[str, Any]:
    def _serialize_sweep(sweep) -> dict[str, Any]:
        return {
            "protocol_id": sweep.protocol.protocol_id,
            "holdout": sweep.protocol.holdout,
            "tags": list(sweep.protocol.tags),
            "dt_ms": sweep.protocol.dt_ms,
            "current_units": sweep.protocol.current_units,
            "recording_site": sweep.recording_site,
            "protocol_metadata": dict(sweep.protocol.metadata),
            "recording_metadata": dict(sweep.metadata),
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


def _create_run_dir(output_root: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_root / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return round(statistics.mean(values), 6)


def _std(values: Sequence[float]) -> float | None:
    if len(values) <= 1:
        return 0.0 if values else None
    return round(statistics.pstdev(values), 6)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            serialized = {key: _csv_value(row.get(key)) for key in fieldnames}
            writer.writerow(serialized)


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, sort_keys=True)
    return value


class _LongBenchmarkLogger:
    def __init__(self, log_path: Path, events_path: Path) -> None:
        self._log_path = log_path
        self._events_path = events_path

    def log(self, message: str, **payload: Any) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        line = f"[{timestamp}] {message}"
        if payload:
            line = f"{line} | {json.dumps(payload, sort_keys=True)}"
        with self._log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        event = {"timestamp": timestamp, "message": message, **payload}
        with self._events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
        print(line, flush=True)
