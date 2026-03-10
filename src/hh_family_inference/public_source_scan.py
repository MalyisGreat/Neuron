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


@dataclass(frozen=True)
class PublicSourceScanConfig:
    scan_root: Path
    output_root: Path
    max_sweeps: int = 4
    downsample_factor: int = 10
    current_scale: float = 1.0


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
    summary = {
        "run_dir": str(run_dir.resolve()),
        "scan_root": str(config.scan_root.resolve()),
        "candidate_count": len(records),
        "top_candidates": records[: min(3, len(records))],
        "table_csv": str((run_dir / "source_table.csv").resolve()),
        "summary_json": str((run_dir / "summary.json").resolve()),
        "summary_markdown": str((run_dir / "summary.md").resolve()),
        "figures": figures,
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
    return "\n".join(lines) + "\n"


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
