from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .features import extract_sweep_features
from .ir import CandidateFamilyMember, DatasetBundle, SweepRecording, json_ready
from .pipeline import FamilyInferenceReport


ESSENTIAL_GRAPH_SUITE = (
    {
        "id": "protocol_overview",
        "title": "Protocol Overview",
        "purpose": "Show the stimulus family, amplitude range, and held-out coverage that determine identifiability.",
        "status": "required",
    },
    {
        "id": "trace_overlays",
        "title": "Observed vs Predicted Traces",
        "purpose": "Overlay observed and predicted voltages across sweeps for the ranked families.",
        "status": "required",
    },
    {
        "id": "heldout_trace_overlays",
        "title": "Held-out Trace Overlays",
        "purpose": "Show whether the top family generalizes beyond the training sweeps.",
        "status": "required_if_holdout",
    },
    {
        "id": "residuals",
        "title": "Residual Traces",
        "purpose": "Reveal structured voltage mismatches that a scalar loss can hide.",
        "status": "required",
    },
    {
        "id": "feature_comparison",
        "title": "Feature Comparison",
        "purpose": "Compare the voltage-trace features that drive e-feature and spike-train validation.",
        "status": "required",
    },
    {
        "id": "family_ranking",
        "title": "Family Ranking",
        "purpose": "Show the train vs held-out tradeoff for the ranked HH family, not just the top winner.",
        "status": "required",
    },
    {
        "id": "parameter_uncertainty",
        "title": "Parameter Uncertainty",
        "purpose": "Expose ensemble uncertainty intervals relative to parameter bounds instead of hiding uncertainty behind a point estimate.",
        "status": "required",
    },
    {
        "id": "channel_support",
        "title": "Channel Support",
        "purpose": "Show retained, weak, and pruned channels explicitly for staged channel selection.",
        "status": "required",
    },
    {
        "id": "posterior_pairplot",
        "title": "Probabilistic Pair Plot",
        "purpose": "Inspect conductance dependence once a richer probabilistic inference stage is enabled.",
        "status": "saved_raw_only",
    },
)


def save_report_artifacts(
    report: FamilyInferenceReport,
    dataset: DatasetBundle,
    backend,
    artifacts_dir: str | Path,
) -> dict[str, Any]:
    root = Path(artifacts_dir)
    root.mkdir(parents=True, exist_ok=True)
    predictions = _predict_ranked_families(report, dataset, backend)
    trace_arrays, trace_index = _build_trace_archive(report, dataset, predictions)
    trace_archive_path = root / "trace_series.npz"
    np.savez_compressed(trace_archive_path, **trace_arrays)
    trace_index_path = root / "trace_index.json"
    _write_json(trace_index_path, trace_index)

    feature_table = _build_feature_table(report, dataset, predictions)
    feature_table_path = root / "feature_table.json"
    _write_json(feature_table_path, feature_table)

    family_table = _build_family_table(report)
    family_table_path = root / "family_table.json"
    _write_json(family_table_path, family_table)

    uncertainty_table = _build_uncertainty_table(report)
    uncertainty_table_path = root / "uncertainty.json"
    _write_json(uncertainty_table_path, uncertainty_table)

    protocol_summary = _build_protocol_summary(dataset)
    protocol_summary_path = root / "protocol_summary.json"
    _write_json(protocol_summary_path, protocol_summary)

    figures: dict[str, str] = {}
    if dataset.sweeps:
        figures["protocol_overview"] = str(_plot_protocol_overview(dataset, root / "protocol_overview.png").resolve())
        figures["trace_overlays"] = str(_plot_trace_overlays(report, dataset, predictions, root / "trace_overlays.png").resolve())
        figures["residuals"] = str(_plot_residuals(report, dataset, predictions, root / "residuals.png").resolve())
        figures["feature_comparison"] = str(_plot_feature_comparison(feature_table, root / "feature_comparison.png").resolve())
    if report.ranked_families:
        figures["family_ranking"] = str(_plot_family_ranking(report, root / "family_ranking.png").resolve())
        figures["parameter_uncertainty"] = str(_plot_parameter_uncertainty(report.ranked_families[0], root / "parameter_uncertainty.png").resolve())
        figures["channel_support"] = str(_plot_channel_support(report, root / "channel_support.png").resolve())
    holdout_sweeps = dataset.holdout_sweeps()
    if holdout_sweeps and report.ranked_families:
        figures["heldout_trace_overlays"] = str(
            _plot_trace_overlays(
                report,
                dataset,
                predictions,
                root / "heldout_trace_overlays.png",
                sweep_filter={sweep.protocol.protocol_id for sweep in holdout_sweeps},
            ).resolve()
        )

    graph_requirements = []
    for item in ESSENTIAL_GRAPH_SUITE:
        generated = item["id"] in figures
        graph_requirements.append(
            {
                **item,
                "generated": generated,
                "file": figures.get(item["id"], ""),
            }
        )

    graph_requirements_path = root / "graph_requirements.json"
    _write_json(graph_requirements_path, graph_requirements)

    manifest = {
        "artifacts_dir": str(root.resolve()),
        "figures": figures,
        "data_files": {
            "trace_archive": str(trace_archive_path.resolve()),
            "trace_index": str(trace_index_path.resolve()),
            "feature_table": str(feature_table_path.resolve()),
            "family_table": str(family_table_path.resolve()),
            "uncertainty": str(uncertainty_table_path.resolve()),
            "protocol_summary": str(protocol_summary_path.resolve()),
            "graph_requirements": str(graph_requirements_path.resolve()),
        },
        "graph_requirements": graph_requirements,
    }
    manifest_path = root / "artifact_manifest.json"
    _write_json(manifest_path, manifest)
    return manifest


def save_benchmark_artifacts(metrics: Mapping[str, float], output_path: str | Path) -> dict[str, str]:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure_path = output.parent / "benchmark_summary.png"
    labels = []
    holdout_losses = []
    adequacy = []
    confidence = []
    runtimes = []
    for prefix in sorted({key.rsplit("_", 2)[0] for key in metrics if key.endswith("_holdout_loss")}):
        labels.append(prefix)
        holdout_losses.append(metrics.get(f"{prefix}_holdout_loss", 0.0))
        adequacy.append(metrics.get(f"{prefix}_protocol_adequacy", 0.0))
        confidence.append(metrics.get(f"{prefix}_confidence_score", 0.0))
        runtimes.append(metrics.get(f"{prefix}_runtime_s", 0.0))
    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(10, 11), constrained_layout=True)
    x = np.arange(len(labels))
    axes[0].bar(x, holdout_losses, color="#4c72b0")
    axes[0].set_title("Held-out Loss by Benchmark")
    axes[0].set_ylabel("Loss")
    axes[1].bar(x - 0.15, adequacy, width=0.3, label="Protocol adequacy", color="#55a868")
    axes[1].bar(x + 0.15, confidence, width=0.3, label="Confidence", color="#c44e52")
    axes[1].set_title("Adequacy and Confidence")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend(loc="lower right")
    axes[2].bar(x, runtimes, color="#8172b3")
    axes[2].set_title("Runtime by Benchmark")
    axes[2].set_ylabel("Seconds")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=15, ha="right")
    for axis in axes[:2]:
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=15, ha="right")
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)
    return {"benchmark_summary": str(figure_path.resolve())}


def _predict_ranked_families(
    report: FamilyInferenceReport,
    dataset: DatasetBundle,
    backend,
) -> dict[tuple[int, str], np.ndarray]:
    predictions: dict[tuple[int, str], np.ndarray] = {}
    for family in report.ranked_families:
        for sweep in dataset.sweeps:
            voltage = backend.simulate(family.fitted_model, family.best_parameters, sweep.protocol).voltage_mV
            predictions[(family.rank, sweep.protocol.protocol_id)] = voltage
    return predictions


def _build_trace_archive(
    report: FamilyInferenceReport,
    dataset: DatasetBundle,
    predictions: Mapping[tuple[int, str], np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arrays: dict[str, np.ndarray] = {}
    series = []
    for sweep in dataset.sweeps:
        protocol_id = sweep.protocol.protocol_id
        safe_protocol = _safe_id(protocol_id)
        time_ms = np.arange(sweep.protocol.current.shape[0], dtype=np.float64) * sweep.protocol.dt_ms
        arrays[f"time__{safe_protocol}"] = time_ms
        arrays[f"current__{safe_protocol}"] = sweep.protocol.current
        arrays[f"target_voltage__{safe_protocol}"] = sweep.voltage_mV
        series.append(
            {
                "role": "target",
                "protocol_id": protocol_id,
                "time_key": f"time__{safe_protocol}",
                "current_key": f"current__{safe_protocol}",
                "voltage_key": f"target_voltage__{safe_protocol}",
                "holdout": sweep.protocol.holdout,
            }
        )
        for family in report.ranked_families:
            key = f"pred_rank{family.rank}__{_safe_id(family.motif_id)}__{safe_protocol}"
            arrays[key] = predictions[(family.rank, protocol_id)]
            series.append(
                {
                    "role": "prediction",
                    "protocol_id": protocol_id,
                    "family_rank": family.rank,
                    "motif_id": family.motif_id,
                    "voltage_key": key,
                    "holdout": sweep.protocol.holdout,
                }
            )
    return arrays, {"series": series}


def _build_feature_table(
    report: FamilyInferenceReport,
    dataset: DatasetBundle,
    predictions: Mapping[tuple[int, str], np.ndarray],
) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for sweep in dataset.sweeps:
        protocol_id = sweep.protocol.protocol_id
        entry = {
            "holdout": sweep.protocol.holdout,
            "target": json_ready(extract_sweep_features(sweep)),
            "families": {},
        }
        for family in report.ranked_families:
            predicted_sweep = SweepRecording(protocol=sweep.protocol, voltage_mV=predictions[(family.rank, protocol_id)])
            entry["families"][family.motif_id] = json_ready(extract_sweep_features(predicted_sweep))
        table[protocol_id] = entry
    return table


def _build_family_table(report: FamilyInferenceReport) -> dict[str, Any]:
    families = []
    for family in report.ranked_families:
        assessment = report.family_assessments.get(family.rank)
        families.append(
            {
                "rank": family.rank,
                "motif_id": family.motif_id,
                "train_total_loss": family.train_total_loss,
                "holdout_total_loss": family.holdout_total_loss,
                "generalization_gap": family.generalization_gap,
                "retrieval_score": family.retrieval_score,
                "ranking_score": family.metrics.get("ranking_score", 0.0),
                "complexity_penalty": family.metrics.get("complexity_penalty", 0.0),
                "complexity_support_score": family.metrics.get("complexity_support_score", 0.0),
                "complexity_penalty_multiplier": family.metrics.get("complexity_penalty_multiplier", 1.0),
                "evidence_support": {
                    tag: family.metrics.get(f"evidence_support_{tag}", 0.0)
                    for tag in ("delay", "rebound", "adaptation", "bursting")
                },
                "retained_channels": list(family.retained_channels),
                "pruned_channels": list(family.pruned_channels),
                "channel_support": json_ready(family.channel_support),
                "weakly_constrained_parameters": list(family.weakly_constrained_parameters),
                "confidence_label": assessment.confidence_label if assessment is not None else "",
                "support_score": assessment.support_score if assessment is not None else 0.0,
            }
        )
    return {"families": families}


def _build_uncertainty_table(report: FamilyInferenceReport) -> dict[str, Any]:
    if not report.ranked_families:
        return {"top_family": None}
    family = report.ranked_families[0]
    parameter_specs = {spec.name: spec for spec in family.fitted_model.parameters}
    parameters = []
    for name, spec in parameter_specs.items():
        interval = family.posterior_intervals.get(name, (family.best_parameters[name], family.best_parameters[name]))
        parameters.append(
            {
                "name": name,
                "lower_bound": spec.lower,
                "upper_bound": spec.upper,
                "best_value": family.best_parameters[name],
                "posterior_low": interval[0],
                "posterior_high": interval[1],
                "weakly_constrained": name in family.weakly_constrained_parameters,
            }
        )
    return {
        "top_family": family.motif_id,
        "parameters": parameters,
        "posterior_samples": json_ready(family.posterior_samples),
    }


def _build_protocol_summary(dataset: DatasetBundle) -> dict[str, Any]:
    sweeps = []
    for sweep in dataset.sweeps:
        current = sweep.protocol.current
        sweeps.append(
            {
                "protocol_id": sweep.protocol.protocol_id,
                "holdout": sweep.protocol.holdout,
                "tags": list(sweep.protocol.tags),
                "duration_ms": sweep.protocol.duration_ms,
                "dt_ms": sweep.protocol.dt_ms,
                "min_current": float(np.min(current)),
                "max_current": float(np.max(current)),
                "mean_current": float(np.mean(current)),
            }
        )
    return {"dataset_id": dataset.cell_id, "sweeps": sweeps}


def _plot_protocol_overview(dataset: DatasetBundle, path: Path) -> Path:
    fig, axes = plt.subplots(nrows=len(dataset.sweeps), ncols=1, figsize=(11, max(3.0, 2.2 * len(dataset.sweeps))), constrained_layout=True)
    if len(dataset.sweeps) == 1:
        axes = [axes]
    for axis, sweep in zip(axes, dataset.sweeps):
        time_ms = np.arange(sweep.protocol.current.shape[0], dtype=np.float64) * sweep.protocol.dt_ms
        color = "#c44e52" if sweep.protocol.holdout else "#4c72b0"
        axis.plot(time_ms, sweep.protocol.current, color=color, linewidth=1.2)
        axis.set_ylabel("uA/cm2")
        tag_text = ", ".join(sweep.protocol.tags) if sweep.protocol.tags else "untagged"
        split = "holdout" if sweep.protocol.holdout else "train"
        axis.set_title(f"{sweep.protocol.protocol_id} ({split}; {tag_text})", fontsize=10, loc="left")
    axes[-1].set_xlabel("Time (ms)")
    fig.suptitle("Stimulus Protocol Overview", fontsize=14)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_trace_overlays(
    report: FamilyInferenceReport,
    dataset: DatasetBundle,
    predictions: Mapping[tuple[int, str], np.ndarray],
    path: Path,
    *,
    sweep_filter: set[str] | None = None,
) -> Path:
    sweeps = [sweep for sweep in dataset.sweeps if sweep_filter is None or sweep.protocol.protocol_id in sweep_filter]
    if not sweeps:
        return path
    rows = max(1, len(sweeps) * 2)
    fig, axes = plt.subplots(nrows=rows, ncols=1, figsize=(12, max(4.0, 2.4 * rows)), constrained_layout=True)
    axes = np.atleast_1d(axes)
    colors = ["#4c72b0", "#55a868", "#c44e52"]
    for index, sweep in enumerate(sweeps):
        voltage_axis = axes[index * 2]
        current_axis = axes[index * 2 + 1]
        time_ms = np.arange(sweep.protocol.current.shape[0], dtype=np.float64) * sweep.protocol.dt_ms
        voltage_axis.plot(time_ms, sweep.voltage_mV, color="black", linewidth=1.4, label="observed")
        for family, color in zip(report.ranked_families, colors):
            voltage_axis.plot(
                time_ms,
                predictions[(family.rank, sweep.protocol.protocol_id)],
                color=color,
                linewidth=1.0,
                alpha=0.9,
                label=f"rank {family.rank} {family.motif_id}",
            )
        voltage_axis.set_ylabel("mV")
        split = "holdout" if sweep.protocol.holdout else "train"
        voltage_axis.set_title(f"{sweep.protocol.protocol_id} ({split})", fontsize=10, loc="left")
        if index == 0:
            voltage_axis.legend(loc="upper right", fontsize=8)
        current_axis.plot(time_ms, sweep.protocol.current, color="#8172b3", linewidth=1.0)
        current_axis.set_ylabel("uA/cm2")
        current_axis.set_xlabel("Time (ms)")
    fig.suptitle("Observed vs Predicted Voltage Traces", fontsize=14)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_residuals(
    report: FamilyInferenceReport,
    dataset: DatasetBundle,
    predictions: Mapping[tuple[int, str], np.ndarray],
    path: Path,
) -> Path:
    top_family = report.ranked_families[0]
    fig, axes = plt.subplots(nrows=len(dataset.sweeps), ncols=1, figsize=(11, max(3.0, 2.2 * len(dataset.sweeps))), constrained_layout=True)
    if len(dataset.sweeps) == 1:
        axes = [axes]
    for axis, sweep in zip(axes, dataset.sweeps):
        time_ms = np.arange(sweep.protocol.current.shape[0], dtype=np.float64) * sweep.protocol.dt_ms
        residual = predictions[(top_family.rank, sweep.protocol.protocol_id)] - sweep.voltage_mV
        axis.plot(time_ms, residual, color="#c44e52", linewidth=1.0)
        axis.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
        axis.set_ylabel("mV")
        axis.set_title(f"{sweep.protocol.protocol_id}", fontsize=10, loc="left")
    axes[-1].set_xlabel("Time (ms)")
    fig.suptitle(f"Residual Traces for Top Family ({top_family.motif_id})", fontsize=14)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_feature_comparison(feature_table: Mapping[str, Any], path: Path) -> Path:
    if not feature_table:
        return path
    protocol_ids = list(feature_table.keys())
    top_family_name = next(iter(feature_table[protocol_ids[0]]["families"]), "")
    feature_names = (
        "spike_count",
        "firing_rate_hz",
        "adaptation_ratio",
        "sag_ratio",
        "rebound_spike_count",
        "subthreshold_deflection_mV",
    )
    target_means = []
    predicted_means = []
    for name in feature_names:
        target_values = []
        predicted_values = []
        for protocol_id in protocol_ids:
            target = feature_table[protocol_id]["target"]
            predicted = feature_table[protocol_id]["families"].get(top_family_name, {})
            target_values.append(float(target.get(name, 0.0) or 0.0))
            predicted_values.append(float(predicted.get(name, 0.0) or 0.0))
        target_means.append(float(np.mean(target_values)))
        predicted_means.append(float(np.mean(predicted_values)))
    x = np.arange(len(feature_names))
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(13, 5), constrained_layout=True)
    axes[0].bar(x - 0.18, target_means, width=0.36, label="observed", color="#4c72b0")
    axes[0].bar(x + 0.18, predicted_means, width=0.36, label=top_family_name, color="#55a868")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(feature_names, rotation=20, ha="right")
    axes[0].set_title("Mean Feature Values")
    axes[0].legend(loc="upper right")
    absolute_errors = [abs(predicted - target) for target, predicted in zip(target_means, predicted_means)]
    axes[1].bar(x, absolute_errors, color="#c44e52")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(feature_names, rotation=20, ha="right")
    axes[1].set_title("Absolute Mean Feature Error")
    fig.suptitle("Feature-Level Validation", fontsize=14)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_family_ranking(report: FamilyInferenceReport, path: Path) -> Path:
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 5), constrained_layout=True)
    train = [family.train_total_loss for family in report.ranked_families]
    holdout = [family.holdout_total_loss for family in report.ranked_families]
    labels = [f"{family.rank}:{family.motif_id}" for family in report.ranked_families]
    complexity = [len(family.retained_channels) for family in report.ranked_families]
    scatter = axes[0].scatter(train, holdout, c=complexity, cmap="viridis", s=80)
    for family in report.ranked_families:
        axes[0].annotate(
            f"{family.rank}",
            (family.train_total_loss, family.holdout_total_loss),
            textcoords="offset points",
            xytext=(6, 3),
            fontsize=9,
        )
    axes[0].set_xlabel("Train loss")
    axes[0].set_ylabel("Hold-out loss")
    axes[0].set_title("Train vs Hold-out Ranking")
    colorbar = fig.colorbar(scatter, ax=axes[0])
    colorbar.set_label("Retained channels")
    axes[1].barh(labels, [family.metrics.get("ranking_score", 0.0) for family in report.ranked_families], color="#8172b3")
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Ranking score")
    axes[1].set_title("Family Ranking Score")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_parameter_uncertainty(family: CandidateFamilyMember, path: Path) -> Path:
    specs = {spec.name: spec for spec in family.fitted_model.parameters}
    names = list(specs.keys())
    fig, ax = plt.subplots(figsize=(11, max(4.5, 0.5 * len(names))), constrained_layout=True)
    y = np.arange(len(names))
    for index, name in enumerate(names):
        spec = specs[name]
        best = family.best_parameters[name]
        low, high = family.posterior_intervals.get(name, (best, best))
        scale = max(1e-9, spec.upper - spec.lower)
        low_norm = (low - spec.lower) / scale
        high_norm = (high - spec.lower) / scale
        best_norm = (best - spec.lower) / scale
        ax.hlines(index, low_norm, high_norm, color="#4c72b0", linewidth=3)
        marker_color = "#c44e52" if name in family.weakly_constrained_parameters else "#55a868"
        ax.plot(best_norm, index, "o", color=marker_color)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("Fraction of parameter bounds")
    ax.set_xlim(0.0, 1.0)
    ax.set_title(f"Parameter Intervals for Top Family ({family.motif_id})")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_channel_support(report: FamilyInferenceReport, path: Path) -> Path:
    family = report.ranked_families[0]
    support = family.channel_support
    names = list(support.keys())
    values = [support[name] for name in names]
    colors = ["#c44e52" if name in family.pruned_channels else "#55a868" for name in names]
    threshold = float(report.metadata.get("fit_config", {}).get("pruning_activity_threshold", 0.2))
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    ax.bar(names, values, color=colors)
    ax.axhline(threshold, color="black", linestyle="--", linewidth=0.9)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Support")
    ax.set_title(f"Channel Support for Top Family ({family.motif_id})")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_") or "item"


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(json_ready(payload), indent=2) + "\n", encoding="utf-8")
