from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    lower: float
    upper: float
    default: float
    transform: str = "linear"
    description: str = ""
    prior_mean: float | None = None
    prior_std: float | None = None


@dataclass(frozen=True)
class MechanismSpec:
    name: str
    region: str
    family: str
    reversal_potential_mV: float
    parameter_names: tuple[str, ...]
    fixed_kinetics: bool = True
    kinetic_modifiers: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MorphologySpec:
    kind: str
    section_groups: Mapping[str, Mapping[str, float]]


@dataclass(frozen=True)
class StimulusProtocol:
    protocol_id: str
    current: np.ndarray
    dt_ms: float
    current_units: str = "uA_per_cm2"
    holdout: bool = False
    tags: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def active_window(self, tol: float = 1e-9) -> tuple[int, int] | None:
        active = np.flatnonzero(np.abs(self.current) > tol)
        if active.size == 0:
            return None
        return int(active[0]), int(active[-1]) + 1

    @property
    def duration_ms(self) -> float:
        return float(self.current.shape[0] * self.dt_ms)


@dataclass(frozen=True)
class SweepRecording:
    protocol: StimulusProtocol
    voltage_mV: np.ndarray
    recording_site: str = "soma"
    metadata: Mapping[str, Any] = field(default_factory=dict)
    sweep_id: str | None = None

    @property
    def key(self) -> str:
        return self.sweep_id or self.protocol.protocol_id


@dataclass(frozen=True)
class DatasetBundle:
    cell_id: str
    sweeps: tuple[SweepRecording, ...]
    source: str = "synthetic"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized = _normalize_sweep_ids(self.sweeps)
        if any(left.sweep_id != right.sweep_id for left, right in zip(normalized, self.sweeps)):
            object.__setattr__(self, "sweeps", normalized)

    def training_sweeps(self) -> tuple[SweepRecording, ...]:
        return tuple(sweep for sweep in self.sweeps if not sweep.protocol.holdout)

    def holdout_sweeps(self) -> tuple[SweepRecording, ...]:
        return tuple(sweep for sweep in self.sweeps if sweep.protocol.holdout)

    def with_sweeps(
        self,
        sweeps: tuple[SweepRecording, ...],
        *,
        metadata_updates: Mapping[str, Any] | None = None,
    ) -> "DatasetBundle":
        metadata = dict(self.metadata)
        if metadata_updates:
            metadata.update(metadata_updates)
        return DatasetBundle(
            cell_id=self.cell_id,
            sweeps=tuple(sweeps),
            source=self.source,
            metadata=metadata,
        )

    def training_view(self) -> "DatasetBundle":
        sweeps = self.training_sweeps() or self.sweeps
        return self.with_sweeps(
            sweeps,
            metadata_updates={
                "selection_scope": "training_only",
                "selection_protocol_ids": tuple(sweep.protocol.protocol_id for sweep in sweeps),
            },
        )


@dataclass(frozen=True)
class CellModelIR:
    model_id: str
    morphology: MorphologySpec
    section_groups: tuple[str, ...]
    mechanisms: tuple[MechanismSpec, ...]
    parameters: tuple[ParameterSpec, ...]
    protocols: tuple[StimulusProtocol, ...]
    recording_sites: tuple[str, ...] = ("soma",)
    backend_preference: tuple[str, ...] = ("torch_hh", "neuron")
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class CandidateFamilyMember:
    rank: int
    motif_id: str
    backend_name: str
    retrieval_score: float
    train_total_loss: float
    holdout_total_loss: float
    generalization_gap: float
    metrics: Mapping[str, float]
    best_parameters: Mapping[str, float]
    posterior_intervals: Mapping[str, tuple[float, float]]
    weakly_constrained_parameters: tuple[str, ...]
    posterior_samples: tuple[Mapping[str, float], ...]
    fitted_model: CellModelIR
    retained_channels: tuple[str, ...] = ()
    pruned_channels: tuple[str, ...] = ()
    channel_support: Mapping[str, float] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


def json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.size > 128:
            return {
                "shape": list(value.shape),
                "min": float(np.min(value)),
                "max": float(np.max(value)),
                "mean": float(np.mean(value)),
            }
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if hasattr(value, "__dataclass_fields__"):
        return {name: json_ready(getattr(value, name)) for name in value.__dataclass_fields__}
    return value


def _normalize_sweep_ids(sweeps: tuple[SweepRecording, ...]) -> tuple[SweepRecording, ...]:
    if not sweeps:
        return sweeps
    base_ids = []
    for sweep in sweeps:
        base_ids.append(
            str(
                sweep.sweep_id
                or sweep.metadata.get("sweep_id")
                or sweep.protocol.metadata.get("sweep_id")
                or sweep.protocol.protocol_id
            )
        )
    counts = Counter(base_ids)
    seen: dict[str, int] = {}
    normalized: list[SweepRecording] = []
    for sweep, base_id in zip(sweeps, base_ids):
        seen[base_id] = seen.get(base_id, 0) + 1
        occurrence = seen[base_id]
        unique_id = base_id if counts[base_id] == 1 else f"{base_id}__rep{occurrence}"
        if sweep.sweep_id == unique_id:
            normalized.append(sweep)
            continue
        normalized.append(replace(sweep, sweep_id=unique_id))
    return tuple(normalized)
