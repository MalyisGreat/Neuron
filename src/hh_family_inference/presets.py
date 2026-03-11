from __future__ import annotations

import json
from pathlib import Path

from .complete_run import CompleteRunConfig
from .fitting import FitConfig
from .losses import LossWeights


ROOT = Path(__file__).resolve().parents[2]


def _resolve_path(base_dir: Path, value: str | None) -> Path | None:
    if value in (None, ""):
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    root_candidate = ROOT / path
    if root_candidate.exists() or str(path).startswith(("runs", "training_presets", "real_data", "examples", ".setup")):
        return root_candidate
    return (base_dir / path).resolve()


def load_complete_run_preset(path: str | Path) -> CompleteRunConfig:
    preset_path = Path(path).resolve()
    payload = json.loads(preset_path.read_text(encoding="utf-8"))
    fit_payload = payload.get("fit", {})
    loss_payload = fit_payload.get("loss_weights", {})
    return CompleteRunConfig(
        output_root=_resolve_path(preset_path.parent, payload.get("output_root")) or (ROOT / "runs" / "prepared"),
        benchmarks=tuple(payload.get("benchmarks", ("tonic_spiker", "adapting_spiker", "rebound_burster"))),
        fit=FitConfig(
            population_size=int(fit_payload.get("population_size", 6)),
            search_generations=int(fit_payload.get("search_generations", 2)),
            elite_fraction=float(fit_payload.get("elite_fraction", 0.5)),
            refine_starts=int(fit_payload.get("refine_starts", 2)),
            coordinate_rounds=int(fit_payload.get("coordinate_rounds", 1)),
            coordinate_step_scale=float(fit_payload.get("coordinate_step_scale", 0.25)),
            gradient_steps=int(fit_payload.get("gradient_steps", 0)),
            learning_rate=float(fit_payload.get("learning_rate", 0.08)),
            bootstrap_fraction=float(fit_payload.get("bootstrap_fraction", 0.8)),
            ensemble_size=int(fit_payload.get("ensemble_size", 4)),
            heldout_weight=float(fit_payload.get("heldout_weight", 0.0)),
            internal_validation_weight=float(fit_payload.get("internal_validation_weight", 0.75)),
            enable_pruning=bool(fit_payload.get("enable_pruning", True)),
            pruning_activity_threshold=float(fit_payload.get("pruning_activity_threshold", 0.2)),
            pruning_score_tolerance=float(fit_payload.get("pruning_score_tolerance", 2.5)),
            use_passive_seed=bool(fit_payload.get("use_passive_seed", False)),
            complexity_penalty_base=float(fit_payload.get("complexity_penalty_base", 0.05)),
            evidence_complexity_discount=float(fit_payload.get("evidence_complexity_discount", 0.0)),
            loss_weights=LossWeights(
                waveform=float(loss_payload.get("waveform", 1.0)),
                spike_timing=float(loss_payload.get("spike_timing", 2.0)),
                feature=float(loss_payload.get("feature", 4.0)),
                subthreshold=float(loss_payload.get("subthreshold", 0.75)),
                derivative=float(loss_payload.get("derivative", 0.0)),
                alignment=float(loss_payload.get("alignment", 0.0)),
                sparsity=float(loss_payload.get("sparsity", 1.0)),
                pathology=float(loss_payload.get("pathology", 1.5)),
            ),
            seed=int(fit_payload.get("seed", 0)),
            search_seed_offsets=tuple(int(item) for item in fit_payload.get("search_seed_offsets", ())),
        ),
        shortlist_size=int(payload.get("shortlist_size", 6)),
        retrieval_diversity_bonus=float(payload.get("retrieval_diversity_bonus", 0.0)),
        top_k=int(payload.get("top_k", 3)),
        adaptive_refit_top_n=int(payload.get("adaptive_refit_top_n", 0)),
        adaptive_refit_score_tolerance=float(payload.get("adaptive_refit_score_tolerance", 0.0)),
        adaptive_refit_population_size=(
            None if payload.get("adaptive_refit_population_size") is None else int(payload["adaptive_refit_population_size"])
        ),
        adaptive_refit_refine_starts=(
            None if payload.get("adaptive_refit_refine_starts") is None else int(payload["adaptive_refit_refine_starts"])
        ),
        adaptive_refit_coordinate_rounds=(
            None
            if payload.get("adaptive_refit_coordinate_rounds") is None
            else int(payload["adaptive_refit_coordinate_rounds"])
        ),
        enable_two_stage_templates=bool(payload.get("enable_two_stage_templates", False)),
        two_stage_stage1_top_n=int(payload.get("two_stage_stage1_top_n", 2)),
        two_stage_template_limit=int(payload.get("two_stage_template_limit", 4)),
        two_stage_top_k=int(payload.get("two_stage_top_k", 3)),
        include_tests=bool(payload.get("include_tests", False)),
        input_json=_resolve_path(preset_path.parent, payload.get("input_json")),
        input_nwb=_resolve_path(preset_path.parent, payload.get("input_nwb")),
        nwb_holdout_protocol_ids=tuple(str(item) for item in payload.get("nwb_holdout_protocol_ids", ())),
        nwb_sweep_numbers=tuple(int(item) for item in payload.get("nwb_sweep_numbers", ())),
        nwb_max_sweeps=None if payload.get("nwb_max_sweeps") is None else int(payload["nwb_max_sweeps"]),
        nwb_downsample_factor=int(payload.get("nwb_downsample_factor", 10)),
        nwb_current_scale=float(payload.get("nwb_current_scale", 1.0)),
        nwb_current_scale_grid=tuple(float(item) for item in payload.get("nwb_current_scale_grid", ())),
        nwb_auto_holdout_count=int(payload.get("nwb_auto_holdout_count", 0)),
        dandi_dandiset_id=payload.get("dandi_dandiset_id"),
        dandi_version=str(payload.get("dandi_version", "draft")),
        dandi_asset_path=payload.get("dandi_asset_path"),
        dandi_download_dir=_resolve_path(preset_path.parent, payload.get("dandi_download_dir")),
        dandi_max_size_bytes=None if payload.get("dandi_max_size_bytes") is None else int(payload["dandi_max_size_bytes"]),
        modeldb_query=payload.get("modeldb_query"),
        modeldb_limit=int(payload.get("modeldb_limit", 5)),
        allen_specimen_id=payload.get("allen_specimen_id"),
        allen_model_id=payload.get("allen_model_id"),
        allen_manifest_path=_resolve_path(preset_path.parent, payload.get("allen_manifest_path") or "allen_manifest.json") or Path(
            "allen_manifest.json"
        ),
        neuron_bundle=_resolve_path(preset_path.parent, payload.get("neuron_bundle")),
        run_bluepyopt_baseline=bool(payload.get("run_bluepyopt_baseline", False)),
        bluepyopt_generations=int(payload.get("bluepyopt_generations", 6)),
        bluepyopt_offspring_size=int(payload.get("bluepyopt_offspring_size", 12)),
    )
