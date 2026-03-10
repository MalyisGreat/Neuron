from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np

from .features import extract_dataset_features
from .ir import DatasetBundle


@dataclass(frozen=True)
class PanelSelectionRecord:
    protocol_id: str
    sweep_number: int | None
    min_current: float
    max_current: float
    mean_current: float
    spike_count: float
    first_spike_latency_ms: float
    adaptation_ratio: float
    rebound_spike_count: float
    sag_ratio: float
    subthreshold_deflection_mV: float
    tags: tuple[str, ...]


@dataclass(frozen=True)
class PanelSelectionResult:
    training_protocol_ids: tuple[str, ...]
    training_sweep_numbers: tuple[int, ...]
    holdout_protocol_ids: tuple[str, ...]
    holdout_sweep_numbers: tuple[int, ...]
    records: tuple[PanelSelectionRecord, ...]


def recommend_feature_diverse_panel(
    dataset: DatasetBundle,
    *,
    fixed_holdout_protocol_ids: tuple[str, ...] = (),
    max_training_sweeps: int = 5,
) -> PanelSelectionResult:
    features = extract_dataset_features(dataset)
    fixed_holdout = set(fixed_holdout_protocol_ids)
    records = tuple(_build_record(sweep, features.per_sweep[sweep.protocol.protocol_id]) for sweep in dataset.sweeps)
    candidates = [record for record in records if record.protocol_id not in fixed_holdout]
    selected: list[PanelSelectionRecord] = []

    prototype_groups = (
        _best_record([record for record in candidates if "hyperpolarizing" in record.tags], key=_hyper_score),
        _best_record([record for record in candidates if "threshold_spiking" in record.tags], key=_threshold_score),
        _best_record([record for record in candidates if "adapting_spiking" in record.tags], key=_adapting_score),
        _best_record([record for record in candidates if "subthreshold_depolarizing" in record.tags], key=_subthreshold_score),
        _best_record([record for record in candidates if "strong_drive" in record.tags], key=_strong_drive_score),
    )
    for record in prototype_groups:
        if record is None or any(existing.protocol_id == record.protocol_id for existing in selected):
            continue
        selected.append(record)
        if len(selected) >= max_training_sweeps:
            break

    while len(selected) < min(max_training_sweeps, len(candidates)):
        remaining = [record for record in candidates if all(existing.protocol_id != record.protocol_id for existing in selected)]
        if not remaining:
            break
        if not selected:
            selected.append(max(remaining, key=_strong_drive_score))
            continue
        next_record = max(remaining, key=lambda record: (_diversity_distance(record, selected), _strong_drive_score(record)))
        selected.append(next_record)

    selected_ids = {record.protocol_id for record in selected}
    return PanelSelectionResult(
        training_protocol_ids=tuple(record.protocol_id for record in selected),
        training_sweep_numbers=tuple(record.sweep_number for record in selected if record.sweep_number is not None),
        holdout_protocol_ids=tuple(record.protocol_id for record in records if record.protocol_id in fixed_holdout),
        holdout_sweep_numbers=tuple(record.sweep_number for record in records if record.protocol_id in fixed_holdout and record.sweep_number is not None),
        records=tuple(
            sorted(
                records,
                key=lambda record: (
                    1 if record.protocol_id in selected_ids else 0,
                    1 if record.protocol_id in fixed_holdout else 0,
                    record.sweep_number or -1,
                ),
                reverse=True,
            )
        ),
    )


def _build_record(sweep, features) -> PanelSelectionRecord:
    current = sweep.protocol.current
    tags: list[str] = []
    mean_current = float(np.mean(current))
    min_current = float(np.min(current))
    max_current = float(np.max(current))
    if features.sag_ratio is not None or mean_current < 0:
        tags.append("hyperpolarizing")
    if max_current > 0 and features.spike_count == 0:
        tags.append("subthreshold_depolarizing")
    if 0 < features.spike_count <= 5:
        tags.append("threshold_spiking")
    if features.spike_count >= 5 and (features.adaptation_ratio or 1.0) >= 1.15:
        tags.append("adapting_spiking")
    if max_current >= 1.5 or features.spike_count >= 10 or abs(mean_current) >= 0.25:
        tags.append("strong_drive")
    if (features.first_spike_latency_ms or 0.0) >= 150.0:
        tags.append("delayed_spiking")
    if features.rebound_spike_count > 0:
        tags.append("rebound")
    return PanelSelectionRecord(
        protocol_id=sweep.protocol.protocol_id,
        sweep_number=sweep.protocol.metadata.get("sweep_number"),
        min_current=min_current,
        max_current=max_current,
        mean_current=mean_current,
        spike_count=float(features.spike_count),
        first_spike_latency_ms=float(features.first_spike_latency_ms or 0.0),
        adaptation_ratio=float(features.adaptation_ratio or 1.0),
        rebound_spike_count=float(features.rebound_spike_count),
        sag_ratio=float(features.sag_ratio or 1.0),
        subthreshold_deflection_mV=float(features.subthreshold_deflection_mV),
        tags=tuple(tags),
    )


def _best_record(records: list[PanelSelectionRecord], key) -> PanelSelectionRecord | None:
    if not records:
        return None
    return max(records, key=key)


def _hyper_score(record: PanelSelectionRecord) -> float:
    return (
        4.0 * record.rebound_spike_count
        + abs(record.subthreshold_deflection_mV)
        + 2.0 * max(0.0, 1.0 - record.sag_ratio)
        + abs(record.min_current)
    )


def _threshold_score(record: PanelSelectionRecord) -> float:
    latency_bonus = math.log1p(record.first_spike_latency_ms)
    spike_bonus = 2.0 - abs(record.spike_count - 2.0)
    return latency_bonus + spike_bonus + abs(record.subthreshold_deflection_mV)


def _adapting_score(record: PanelSelectionRecord) -> float:
    return record.adaptation_ratio + 0.05 * record.spike_count + 0.001 * record.first_spike_latency_ms


def _subthreshold_score(record: PanelSelectionRecord) -> float:
    return abs(record.subthreshold_deflection_mV) + record.max_current


def _strong_drive_score(record: PanelSelectionRecord) -> float:
    return record.max_current + 0.1 * record.spike_count + 0.001 * record.first_spike_latency_ms


def _diversity_distance(record: PanelSelectionRecord, selected: list[PanelSelectionRecord]) -> float:
    vector = np.asarray(
        [
            record.mean_current,
            record.min_current,
            record.max_current,
            record.spike_count,
            record.first_spike_latency_ms / 1000.0,
            record.adaptation_ratio,
            record.rebound_spike_count,
            record.sag_ratio,
            record.subthreshold_deflection_mV / 10.0,
        ],
        dtype=np.float64,
    )
    selected_vectors = [
        np.asarray(
            [
                item.mean_current,
                item.min_current,
                item.max_current,
                item.spike_count,
                item.first_spike_latency_ms / 1000.0,
                item.adaptation_ratio,
                item.rebound_spike_count,
                item.sag_ratio,
                item.subthreshold_deflection_mV / 10.0,
            ],
            dtype=np.float64,
        )
        for item in selected
    ]
    return float(min(np.linalg.norm(vector - candidate) for candidate in selected_vectors))
