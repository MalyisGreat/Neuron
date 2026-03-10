from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from ..ir import DatasetBundle, StimulusProtocol, SweepRecording
from .external import require_dependency


def _normalized_unit(unit: str) -> str:
    return unit.strip().lower().replace(" ", "_")


def _series_values_in_units(series) -> np.ndarray:
    if hasattr(series, "get_data_in_units"):
        return np.asarray(series.get_data_in_units()[:], dtype=np.float64)
    raw = np.asarray(series.data[:], dtype=np.float64)
    conversion = float(getattr(series, "conversion", 1.0) or 1.0)
    offset = float(getattr(series, "offset", 0.0) or 0.0)
    return raw * conversion + offset


def _to_millivolts(values: np.ndarray, unit: str) -> np.ndarray:
    unit_lower = _normalized_unit(unit)
    if unit_lower in {"v", "volt", "volts"}:
        return values * 1000.0
    return values


def _to_picoamps(values: np.ndarray, unit: str) -> np.ndarray:
    unit_lower = _normalized_unit(unit)
    scale = {
        "a": 1e12,
        "amp": 1e12,
        "amps": 1e12,
        "ampere": 1e12,
        "amperes": 1e12,
        "ma": 1e9,
        "milliamp": 1e9,
        "milliamps": 1e9,
        "milliampere": 1e9,
        "milliamperes": 1e9,
        "ua": 1e6,
        "microamp": 1e6,
        "microamps": 1e6,
        "microampere": 1e6,
        "microamperes": 1e6,
        "na": 1e3,
        "nanoamp": 1e3,
        "nanoamps": 1e3,
        "nanoampere": 1e3,
        "nanoamperes": 1e3,
        "pa": 1.0,
        "picoamp": 1.0,
        "picoamps": 1.0,
        "picoampere": 1.0,
        "picoamperes": 1.0,
    }.get(unit_lower)
    if scale is None:
        return values
    return values * scale


@dataclass(frozen=True)
class NWBSweepSummary:
    sweep_number: int
    acquisition_name: str
    acquisition_type: str
    stimulus_name: str
    stimulus_type: str
    sample_count: int
    dt_ms: float
    current_min_pA: float
    current_max_pA: float
    voltage_min_mV: float
    voltage_max_mV: float
    category: str


def _sweep_category(current_min_pA: float, current_max_pA: float, tol_pA: float = 1e-6) -> str:
    has_negative = current_min_pA < -tol_pA
    has_positive = current_max_pA > tol_pA
    if has_negative and has_positive:
        return "mixed"
    if has_positive:
        return "depolarizing_only"
    if has_negative:
        return "hyperpolarizing_only"
    return "zero"


def recommend_nwb_sweeps(summaries: Sequence[NWBSweepSummary], max_sweeps: int) -> tuple[int, ...]:
    if max_sweeps <= 0 or not summaries:
        return ()
    by_category: dict[str, list[NWBSweepSummary]] = {
        "mixed": [],
        "depolarizing_only": [],
        "hyperpolarizing_only": [],
        "zero": [],
    }
    for summary in summaries:
        by_category.setdefault(summary.category, []).append(summary)

    def _largest_positive(items: Sequence[NWBSweepSummary]) -> NWBSweepSummary | None:
        return max(items, key=lambda item: (item.current_max_pA, item.sample_count), default=None)

    def _largest_negative(items: Sequence[NWBSweepSummary]) -> NWBSweepSummary | None:
        return min(items, key=lambda item: (item.current_min_pA, -item.sample_count), default=None)

    def _second_largest_negative(items: Sequence[NWBSweepSummary]) -> NWBSweepSummary | None:
        ranked = sorted(items, key=lambda item: (item.current_min_pA, -item.sample_count))
        return ranked[1] if len(ranked) >= 2 else None

    def _smallest_positive(items: Sequence[NWBSweepSummary]) -> NWBSweepSummary | None:
        positive = [item for item in items if item.current_max_pA > 0]
        return min(positive, key=lambda item: (item.current_max_pA, item.sample_count), default=None)

    selected: list[int] = []
    negative_rich = by_category.get("hyperpolarizing_only", []) + by_category.get("mixed", [])
    candidates = (
        _largest_negative(negative_rich),
        _second_largest_negative(negative_rich) if max_sweeps >= 4 else None,
        _smallest_positive(by_category.get("depolarizing_only", [])),
        _largest_positive(by_category.get("mixed", [])),
        _largest_positive(by_category.get("depolarizing_only", [])),
    )
    for item in candidates:
        if item is None or item.sweep_number in selected:
            continue
        selected.append(item.sweep_number)
        if len(selected) >= max_sweeps:
            return tuple(selected)

    remaining = sorted(
        summaries,
        key=lambda item: (abs(item.current_max_pA - item.current_min_pA), item.sample_count),
        reverse=True,
    )
    for item in remaining:
        if item.sweep_number in selected:
            continue
        selected.append(item.sweep_number)
        if len(selected) >= max_sweeps:
            break
    return tuple(selected)


def recommend_nwb_holdouts(summaries: Sequence[NWBSweepSummary], count: int) -> tuple[int, ...]:
    if count <= 0 or not summaries:
        return ()
    category_counts: dict[str, int] = {}
    for summary in summaries:
        category_counts[summary.category] = category_counts.get(summary.category, 0) + 1
    eligible = [summary for summary in summaries if category_counts.get(summary.category, 0) > 1]
    pool = eligible or list(summaries)
    ranked = sorted(
        pool,
        key=lambda item: (
            1 if category_counts.get(item.category, 0) > 1 else 0,
            1 if item.category == "mixed" else 0,
            1 if item.category == "depolarizing_only" else 0,
            abs(item.current_max_pA),
            abs(item.current_min_pA),
            item.sample_count,
        ),
        reverse=True,
    )
    return tuple(item.sweep_number for item in ranked[:count])


class NWBAdapter:
    def inspect_dataset(
        self,
        path: str | Path,
        *,
        include_non_current_clamp: bool = False,
        max_sweeps: int | None = None,
    ) -> dict[str, object]:
        pynwb = require_dependency("pynwb")
        path = Path(path)
        summaries: list[NWBSweepSummary] = []
        acquisition_type_counts: dict[str, int] = {}
        stimulus_type_counts: dict[str, int] = {}
        with pynwb.NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
            nwbfile = io.read()
            stimulus_by_sweep = {}
            for name, series in nwbfile.stimulus.items():
                sweep_number = getattr(series, "sweep_number", None)
                if sweep_number is not None:
                    stimulus_by_sweep[int(sweep_number)] = (name, series)
                stimulus_type = type(series).__name__
                stimulus_type_counts[stimulus_type] = stimulus_type_counts.get(stimulus_type, 0) + 1
            for name, response in nwbfile.acquisition.items():
                acquisition_type = type(response).__name__
                acquisition_type_counts[acquisition_type] = acquisition_type_counts.get(acquisition_type, 0) + 1
                sweep_number = getattr(response, "sweep_number", None)
                if sweep_number is None:
                    continue
                sweep_number = int(sweep_number)
                stimulus_info = stimulus_by_sweep.get(sweep_number)
                if stimulus_info is None:
                    continue
                stimulus_name, stimulus = stimulus_info
                if not include_non_current_clamp:
                    if acquisition_type != "CurrentClampSeries" or type(stimulus).__name__ != "CurrentClampStimulusSeries":
                        continue
                current = _to_picoamps(_series_values_in_units(stimulus), str(getattr(stimulus, "unit", "A")))
                voltage = _to_millivolts(_series_values_in_units(response), str(getattr(response, "unit", "mV")))
                rate = float(getattr(response, "rate", 0.0))
                if rate <= 0:
                    continue
                summaries.append(
                    NWBSweepSummary(
                        sweep_number=sweep_number,
                        acquisition_name=str(name),
                        acquisition_type=acquisition_type,
                        stimulus_name=str(stimulus_name),
                        stimulus_type=type(stimulus).__name__,
                        sample_count=int(voltage.shape[0]),
                        dt_ms=1000.0 / rate,
                        current_min_pA=float(np.min(current)),
                        current_max_pA=float(np.max(current)),
                        voltage_min_mV=float(np.min(voltage)),
                        voltage_max_mV=float(np.max(voltage)),
                        category=_sweep_category(float(np.min(current)), float(np.max(current))),
                    )
                )
        recommended = recommend_nwb_sweeps(summaries, max_sweeps or min(4, len(summaries)))
        recommended_holdouts = recommend_nwb_holdouts(
            [summary for summary in summaries if summary.sweep_number in recommended],
            1 if len(recommended) >= 3 else 0,
        )
        return {
            "path": str(path),
            "acquisition_type_counts": acquisition_type_counts,
            "stimulus_type_counts": stimulus_type_counts,
            "paired_sweep_count": len(summaries),
            "recommended_sweep_numbers": list(recommended),
            "recommended_holdout_sweep_numbers": list(recommended_holdouts),
            "sweeps": [asdict(summary) for summary in summaries],
        }

    def load_dataset(
        self,
        path: str | Path,
        *,
        cell_id: str | None = None,
        holdout_protocol_ids: Iterable[str] = (),
        sweep_numbers: Iterable[int] | None = None,
        max_sweeps: int | None = None,
        downsample_factor: int = 1,
        current_scale: float = 1.0,
        auto_holdout_count: int = 0,
    ) -> DatasetBundle:
        pynwb = require_dependency("pynwb")
        if downsample_factor <= 0:
            raise ValueError("downsample_factor must be positive.")
        holdout = {str(item) for item in holdout_protocol_ids}
        path = Path(path)
        inspection = self.inspect_dataset(path, max_sweeps=max_sweeps)
        summaries = [NWBSweepSummary(**item) for item in inspection["sweeps"]]
        if sweep_numbers is None:
            if max_sweeps is None:
                selected_sweeps = {summary.sweep_number for summary in summaries}
            else:
                selected_sweeps = set(inspection["recommended_sweep_numbers"])
        else:
            selected_sweeps = {int(item) for item in sweep_numbers}
        if not holdout and auto_holdout_count > 0:
            selected_summaries = [summary for summary in summaries if summary.sweep_number in selected_sweeps]
            holdout = {str(item) for item in recommend_nwb_holdouts(selected_summaries, auto_holdout_count)}
        sweeps = []
        with pynwb.NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
            nwbfile = io.read()
            stimulus_by_sweep = {}
            for name, series in nwbfile.stimulus.items():
                sweep_number = getattr(series, "sweep_number", None)
                if sweep_number is not None:
                    stimulus_by_sweep[int(sweep_number)] = (name, series)
            for name, response in nwbfile.acquisition.items():
                sweep_number = getattr(response, "sweep_number", None)
                if sweep_number is None:
                    continue
                sweep_number = int(sweep_number)
                if sweep_number not in selected_sweeps:
                    continue
                stimulus_info = stimulus_by_sweep.get(sweep_number)
                if stimulus_info is None:
                    continue
                stimulus_name, stimulus = stimulus_info
                if type(response).__name__ != "CurrentClampSeries" or type(stimulus).__name__ != "CurrentClampStimulusSeries":
                    continue
                current = _to_picoamps(_series_values_in_units(stimulus), str(getattr(stimulus, "unit", "A")))
                voltage = _to_millivolts(_series_values_in_units(response), str(getattr(response, "unit", "mV")))
                rate = float(getattr(response, "rate", 0.0))
                if rate <= 0:
                    raise ValueError(f"Response series '{name}' does not define a positive sample rate.")
                if downsample_factor > 1:
                    current = current[::downsample_factor]
                    voltage = voltage[::downsample_factor]
                current = current * current_scale
                protocol_id = f"sweep_{sweep_number}"
                protocol = StimulusProtocol(
                    protocol_id=protocol_id,
                    current=current,
                    dt_ms=(1000.0 / rate) * downsample_factor,
                    current_units="pA_scaled" if current_scale != 1.0 else "pA",
                    holdout=protocol_id in holdout or str(sweep_number) in holdout,
                    tags=("nwb", "current_clamp", _sweep_category(float(np.min(current)), float(np.max(current)))),
                    metadata={
                        "sweep_number": sweep_number,
                        "stimulus_name": str(stimulus_name),
                        "response_name": str(name),
                        "source_current_units": str(getattr(stimulus, "unit", "A")),
                        "source_voltage_units": str(getattr(response, "unit", "mV")),
                        "applied_current_scale": current_scale,
                    },
                )
                sweeps.append(
                    SweepRecording(
                        protocol=protocol,
                        voltage_mV=voltage,
                        metadata={
                            "response_type": type(response).__name__,
                            "stimulus_type": type(stimulus).__name__,
                        },
                    )
                )
        if not sweeps:
            raise ValueError(f"No current-clamp sweeps were loaded from '{path}'.")
        return DatasetBundle(
            cell_id=cell_id or path.stem,
            sweeps=tuple(sweeps),
            source="nwb",
            metadata={
                "path": str(path),
                "selected_sweep_numbers": sorted(selected_sweeps),
                "recommended_sweep_numbers": inspection["recommended_sweep_numbers"],
                "recommended_holdout_sweep_numbers": inspection["recommended_holdout_sweep_numbers"],
                "downsample_factor": downsample_factor,
                "current_scale": current_scale,
            },
        )
