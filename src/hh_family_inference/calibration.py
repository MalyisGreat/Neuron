from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean
from typing import Iterable, Sequence

from .adapters import NWBAdapter
from .backends.torch_hh import TorchHHBackend
from .fitting import FitConfig
from .ir import DatasetBundle, SweepRecording
from .pipeline import FamilyInferencePipeline, PipelineConfig


@dataclass(frozen=True)
class CurrentScaleTrial:
    current_scale: float
    selection_loss: float
    fold_holdout_losses: tuple[float, ...]
    fold_top_families: tuple[str, ...]
    train_protocol_ids: tuple[str, ...]


@dataclass(frozen=True)
class CurrentScaleCalibrationResult:
    selected_current_scale: float
    selection_metric: str
    trials: tuple[CurrentScaleTrial, ...]
    training_sweep_numbers: tuple[int, ...]
    holdout_sweep_numbers: tuple[int, ...]
    downsample_factor: int

    def to_dict(self) -> dict[str, object]:
        return {
            "selected_current_scale": self.selected_current_scale,
            "selection_metric": self.selection_metric,
            "training_sweep_numbers": list(self.training_sweep_numbers),
            "holdout_sweep_numbers": list(self.holdout_sweep_numbers),
            "downsample_factor": self.downsample_factor,
            "trials": [asdict(trial) for trial in self.trials],
        }


def calibrate_nwb_current_scale(
    *,
    path: str | Path,
    sweep_numbers: Sequence[int],
    holdout_sweep_numbers: Iterable[int],
    current_scale_grid: Sequence[float],
    downsample_factor: int,
    shortlist_size: int,
    top_k: int,
    fit: FitConfig,
) -> CurrentScaleCalibrationResult:
    holdout = {int(item) for item in holdout_sweep_numbers}
    training_sweeps = tuple(int(item) for item in sweep_numbers if int(item) not in holdout)
    if not training_sweeps:
        raise ValueError("Current-scale calibration needs at least one training sweep.")
    if not current_scale_grid:
        raise ValueError("Current-scale calibration requires a non-empty current_scale_grid.")
    adapter = NWBAdapter()
    backend = TorchHHBackend()
    trials: list[CurrentScaleTrial] = []
    for scale in current_scale_grid:
        dataset = adapter.load_dataset(
            path,
            sweep_numbers=training_sweeps,
            holdout_protocol_ids=(),
            downsample_factor=downsample_factor,
            current_scale=float(scale),
            auto_holdout_count=0,
        )
        fold_holdout_losses: list[float] = []
        fold_top_families: list[str] = []
        for fold_dataset in _leave_one_out_datasets(dataset):
            pipeline = FamilyInferencePipeline(
                backend,
                PipelineConfig(shortlist_size=shortlist_size, top_k=top_k, fit=fit),
            )
            report = pipeline.run(fold_dataset)
            top = report.ranked_families[0]
            fold_holdout_losses.append(float(top.holdout_total_loss))
            fold_top_families.append(top.motif_id)
        trials.append(
            CurrentScaleTrial(
                current_scale=float(scale),
                selection_loss=float(mean(fold_holdout_losses)),
                fold_holdout_losses=tuple(fold_holdout_losses),
                fold_top_families=tuple(fold_top_families),
                train_protocol_ids=tuple(sweep.protocol.protocol_id for sweep in dataset.sweeps),
            )
        )
    best = min(trials, key=lambda item: (item.selection_loss, item.current_scale))
    return CurrentScaleCalibrationResult(
        selected_current_scale=best.current_scale,
        selection_metric="mean_leave_one_training_sweep_out_holdout_loss",
        trials=tuple(trials),
        training_sweep_numbers=training_sweeps,
        holdout_sweep_numbers=tuple(sorted(holdout)),
        downsample_factor=downsample_factor,
    )


def _leave_one_out_datasets(dataset: DatasetBundle) -> tuple[DatasetBundle, ...]:
    folds: list[DatasetBundle] = []
    for heldout_protocol_id in (sweep.protocol.protocol_id for sweep in dataset.sweeps):
        sweeps: list[SweepRecording] = []
        for sweep in dataset.sweeps:
            sweeps.append(
                replace(
                    sweep,
                    protocol=replace(sweep.protocol, holdout=sweep.protocol.protocol_id == heldout_protocol_id),
                )
            )
        folds.append(
            DatasetBundle(
                cell_id=dataset.cell_id,
                sweeps=tuple(sweeps),
                source=dataset.source,
                metadata=dataset.metadata,
            )
        )
    return tuple(folds)
