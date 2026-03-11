from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .adapters import NWBAdapter
from .assessment import assess_protocol_set
from .features import extract_dataset_features


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCAN_READY_CURRENT_SCALE_GRID = (0.006, 0.008, 0.01, 0.012, 0.014)


@dataclass(frozen=True)
class PublicSourceScanConfig:
    scan_root: Path
    output_root: Path
    max_sweeps: int = 4
    downsample_factor: int = 10
    current_scale: float = 1.0
    export_presets_dir: Path | None = None
    export_top_k: int = 0
    preset_output_root: Path | None = None
    preset_current_scale_grid: tuple[float, ...] = DEFAULT_SCAN_READY_CURRENT_SCALE_GRID


def run_public_source_scan(config: PublicSourceScanConfig) -> dict[str, Any]:
    run_dir = _create_run_dir(config.output_root)
    adapter = NWBAdapter()
    records: list[dict[str, Any]] = []
    for nwb_path in sorted(config.scan_root.glob("sub-*/*.nwb")):
        inspection = adapter.inspect_dataset(nwb_path, max_sweeps=config.max_sweeps)
        recommended = tuple(int(item) for item in inspection.get("recommended_sweep_numbers", ()))
        holdouts = tuple(int(item) for item in inspection.get("recommended_holdout_sweep_numbers", ()))
        if not recommended:
            continue
        dataset = adapter.load_dataset(
            nwb_path,
            sweep_numbers=recommended,
            holdout_protocol_ids=tuple(str(item) for item in holdouts),
            downsample_factor=config.downsample_factor,
            current_scale=config.current_scale,
        )
        assessment = assess_protocol_set(dataset)
        features = extract_dataset_features(dataset.training_view())
        paired_sweep_count = int(inspection.get("paired_sweep_count", 0))
        score_components = {
            "adequacy": 0.55 * assessment.adequacy_score,
            "dynamic_range": 0.25 * min(1.0, assessment.dynamic_range_current / 2000.0),
            "paired_sweeps": 0.1 * min(1.0, paired_sweep_count / 40.0),
            "spike_count": 0.1 * min(1.0, float(features.summary.get("mean_spike_count", 0.0)) / 5.0),
        }
        record = {
            "subject_id": nwb_path.parent.name,
            "nwb_path": str(nwb_path.resolve()),
            "paired_sweep_count": paired_sweep_count,
            "recommended_sweep_numbers": list(recommended),
            "recommended_holdout_sweep_numbers": list(holdouts),
            "train_sweeps": len(dataset.training_sweeps()),
            "holdout_sweeps": len(dataset.holdout_sweeps()),
            "protocol_adequacy": round(float(assessment.adequacy_score), 6),
            "dynamic_range_current": round(float(assessment.dynamic_range_current), 6),
            "mean_spike_count": round(float(features.summary.get("mean_spike_count", 0.0)), 6),
            "mean_first_spike_latency_ms": round(float(features.summary.get("mean_first_spike_latency_ms", 0.0)), 6),
            "mean_adaptation_ratio": round(float(features.summary.get("mean_adaptation_ratio", 0.0)), 6),
            "mean_rebound_spike_count": round(float(features.summary.get("mean_rebound_spike_count", 0.0)), 6),
            "score_components": {key: round(value, 6) for key, value in score_components.items()},
            "scan_score": round(sum(score_components.values()), 6),
            "warnings": list(assessment.warnings),
            "recommendations": list(assessment.recommendations),
        }
        records.append(record)

    records.sort(
        key=lambda item: (
            float(item["scan_score"]),
            float(item["protocol_adequacy"]),
            float(item["dynamic_range_current"]),
            float(item["paired_sweep_count"]),
        ),
        reverse=True,
    )
    figures_dir = run_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures = _save_scan_figures(records, figures_dir)
    preset_exports = _export_scan_presets(records, config, run_dir)
    summary = {
        "run_dir": str(run_dir.resolve()),
        "scan_root": str(config.scan_root.resolve()),
        "candidate_count": len(records),
        "top_candidates": records[: min(3, len(records))],
        "table_csv": str((run_dir / "source_table.csv").resolve()),
        "summary_json": str((run_dir / "summary.json").resolve()),
        "summary_markdown": str((run_dir / "summary.md").resolve()),
        "figures": figures,
        "preset_exports": preset_exports,
    }
    _write_json(run_dir / "summary.json", summary)
    _write_json(run_dir / "source_records.json", {"records": records})
    _write_csv(run_dir / "source_table.csv", records)
    (run_dir / "summary.md").write_text(_render_summary_markdown(summary, records), encoding="utf-8")
    return summary


def _save_scan_figures(records: list[dict[str, Any]], output_dir: Path) -> dict[str, str]:
    if not records:
        return {}
    labels = [str(item["subject_id"]) for item in records]
    scores = [float(item["scan_score"]) for item in records]
    dynamic_ranges = [float(item["dynamic_range_current"]) for item in records]

    plt.figure(figsize=(10, 4.8))
    plt.bar(labels, scores, color="#335c67")
    plt.ylabel("Heuristic source score")
    plt.xlabel("Subject")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    score_path = output_dir / "source_priority.png"
    plt.savefig(score_path, dpi=160)
    plt.close()

    plt.figure(figsize=(10, 4.8))
    plt.bar(labels, dynamic_ranges, color="#9e2a2b")
    plt.ylabel("Current dynamic range (pA)")
    plt.xlabel("Subject")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    dynamic_path = output_dir / "dynamic_range.png"
    plt.savefig(dynamic_path, dpi=160)
    plt.close()

    return {
        "source_priority": str(score_path.resolve()),
        "dynamic_range": str(dynamic_path.resolve()),
    }


def _render_summary_markdown(summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    lines = [
        "# Public Source Scan",
        "",
        f"- Scan root: `{summary['scan_root']}`",
        f"- Candidate count: `{summary['candidate_count']}`",
        "",
        "## Top candidates",
        "",
    ]
    for index, record in enumerate(records[: min(5, len(records))], start=1):
        lines.extend(
            [
                f"{index}. `{record['subject_id']}`",
                f"   - Score: `{record['scan_score']}`",
                f"   - Recommended sweeps: `{record['recommended_sweep_numbers']}` with holdout `{record['recommended_holdout_sweep_numbers']}`",
                f"   - Protocol adequacy: `{record['protocol_adequacy']}`",
                f"   - Dynamic range (pA): `{record['dynamic_range_current']}`",
                f"   - Mean spike count on training sweeps: `{record['mean_spike_count']}`",
            ]
        )
    preset_exports = summary.get("preset_exports", [])
    if preset_exports:
        lines.extend(
            [
                "",
                "## Exported presets",
                "",
            ]
        )
        for index, export in enumerate(preset_exports, start=1):
            lines.extend(
                [
                    f"{index}. `{export['name']}`",
                    f"   - Subject: `{export['subject_id']}`",
                    f"   - Preset path: `{export['preset_path']}`",
                ]
            )
    return "\n".join(lines) + "\n"


def _export_scan_presets(
    records: list[dict[str, Any]],
    config: PublicSourceScanConfig,
    run_dir: Path,
) -> list[dict[str, Any]]:
    if config.export_presets_dir is None or config.export_top_k <= 0 or not records:
        return []
    export_dir = config.export_presets_dir
    export_dir.mkdir(parents=True, exist_ok=True)
    exports: list[dict[str, Any]] = []
    for record in records[: min(config.export_top_k, len(records))]:
        preset = _build_scan_ready_preset(record, config, run_dir)
        preset_path = export_dir / f"{preset['name']}.json"
        _write_json(preset_path, preset)
        exports.append(
            {
                "name": preset["name"],
                "subject_id": record["subject_id"],
                "preset_path": str(preset_path.resolve()),
                "scan_score": record["scan_score"],
            }
        )
    _write_json(
        export_dir / "scan_recommended_panel.json",
        {
            "generated_from": str((run_dir / "summary.json").resolve()),
            "scan_root": str(config.scan_root.resolve()),
            "presets": exports,
        },
    )
    return exports


def _build_scan_ready_preset(
    record: dict[str, Any],
    config: PublicSourceScanConfig,
    run_dir: Path,
) -> dict[str, Any]:
    nwb_path = Path(str(record["nwb_path"]))
    dandi_meta = _infer_dandi_metadata(config.scan_root, nwb_path)
    source_prefix = f"dandi_{dandi_meta['dandiset_id']}" if dandi_meta is not None else "public_nwb"
    subject_id = str(record["subject_id"])
    name = f"{source_prefix}_{subject_id}_scan_ready"
    output_root = (config.preset_output_root or (ROOT / "runs" / "prepared_training")) / name
    preset = {
        "name": name,
        "description": (
            "Scan-promoted real public-cell benchmark preset with a fixed train/hold-out split, "
            f"scan score {record['scan_score']}, and a stronger real-data search budget."
        ),
        "output_root": _path_for_preset(output_root),
        "benchmarks": [],
        "include_tests": False,
        "fit": {
            "population_size": 8,
            "search_generations": 4,
            "elite_fraction": 0.5,
            "refine_starts": 3,
            "coordinate_rounds": 1,
            "gradient_steps": 0,
            "learning_rate": 0.08,
            "internal_validation_weight": 0.75,
            "use_passive_seed": True,
            "complexity_penalty_base": 0.05,
            "evidence_complexity_discount": 0.35,
            "loss_weights": {
                "waveform": 1.0,
                "spike_timing": 2.2,
                "feature": 3.5,
                "subthreshold": 1.0,
                "derivative": 0.15,
                "alignment": 0.45,
                "sparsity": 0.5,
                "pathology": 1.5,
            },
            "seed": 0,
        },
        "shortlist_size": 7,
        "retrieval_diversity_bonus": 0.25,
        "top_k": 3,
        "adaptive_refit_top_n": 3,
        "adaptive_refit_score_tolerance": 0.75,
        "adaptive_refit_population_size": 12,
        "adaptive_refit_refine_starts": 4,
        "adaptive_refit_coordinate_rounds": 2,
        "nwb_sweep_numbers": list(record["recommended_sweep_numbers"]),
        "nwb_holdout_protocol_ids": [str(item) for item in record["recommended_holdout_sweep_numbers"]],
        "nwb_max_sweeps": None,
        "nwb_downsample_factor": config.downsample_factor,
        "nwb_current_scale_grid": [float(item) for item in config.preset_current_scale_grid],
        "nwb_auto_holdout_count": 0,
        "modeldb_query": None,
        "source_scan_run_dir": str(run_dir.resolve()),
        "source_scan_score": record["scan_score"],
        "source_protocol_adequacy": record["protocol_adequacy"],
    }
    if dandi_meta is not None:
        preset.update(
            {
                "dandi_dandiset_id": dandi_meta["dandiset_id"],
                "dandi_version": dandi_meta["version"],
                "dandi_asset_path": dandi_meta["asset_path"],
                "dandi_download_dir": dandi_meta["download_dir"],
                "dandi_max_size_bytes": 50_000_000,
            }
        )
    else:
        preset["input_nwb"] = _path_for_preset(nwb_path)
    return preset


def _infer_dandi_metadata(scan_root: Path, nwb_path: Path) -> dict[str, str] | None:
    parent_name = scan_root.parent.name
    if not parent_name.startswith("dandi_"):
        return None
    try:
        asset_path = nwb_path.relative_to(scan_root).as_posix()
    except ValueError:
        return None
    return {
        "dandiset_id": parent_name.split("_", 1)[1],
        "version": scan_root.name,
        "asset_path": asset_path,
        "download_dir": _path_for_preset(scan_root.parent),
    }


def _path_for_preset(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _create_run_dir(output_root: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_root / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = [
        "subject_id",
        "nwb_path",
        "paired_sweep_count",
        "recommended_sweep_numbers",
        "recommended_holdout_sweep_numbers",
        "train_sweeps",
        "holdout_sweeps",
        "protocol_adequacy",
        "dynamic_range_current",
        "mean_spike_count",
        "mean_first_spike_latency_ms",
        "mean_adaptation_ratio",
        "mean_rebound_spike_count",
        "scan_score",
        "score_components",
        "warnings",
        "recommendations",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = dict(record)
            for key in ("recommended_sweep_numbers", "recommended_holdout_sweep_numbers", "score_components", "warnings", "recommendations"):
                row[key] = json.dumps(row[key], sort_keys=True)
            writer.writerow(row)
