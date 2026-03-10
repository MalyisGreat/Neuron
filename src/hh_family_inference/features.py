from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .ir import DatasetBundle, SweepRecording


@dataclass(frozen=True)
class SweepFeatures:
    protocol_id: str
    spike_count: float
    firing_rate_hz: float
    first_spike_latency_ms: float | None
    adaptation_ratio: float | None
    steady_state_voltage_mV: float
    baseline_voltage_mV: float
    peak_voltage_mV: float
    trough_voltage_mV: float
    sag_ratio: float | None
    rebound_spike_count: float
    subthreshold_deflection_mV: float
    spike_times_ms: tuple[float, ...]

    def numeric_summary(self) -> dict[str, float]:
        return {
            "spike_count": float(self.spike_count),
            "firing_rate_hz": float(self.firing_rate_hz),
            "first_spike_latency_ms": float(self.first_spike_latency_ms or 0.0),
            "adaptation_ratio": float(self.adaptation_ratio or 1.0),
            "steady_state_voltage_mV": float(self.steady_state_voltage_mV),
            "baseline_voltage_mV": float(self.baseline_voltage_mV),
            "peak_voltage_mV": float(self.peak_voltage_mV),
            "trough_voltage_mV": float(self.trough_voltage_mV),
            "sag_ratio": float(self.sag_ratio or 1.0),
            "rebound_spike_count": float(self.rebound_spike_count),
            "subthreshold_deflection_mV": float(self.subthreshold_deflection_mV),
        }


@dataclass(frozen=True)
class DatasetFeatures:
    per_sweep: Mapping[str, SweepFeatures]
    summary: Mapping[str, float]
    qc: Mapping[str, Any]
    external: Mapping[str, Any]


def detect_spikes(voltage_mV: np.ndarray, dt_ms: float, threshold_mV: float = 0.0, refractory_ms: float = 1.5) -> list[int]:
    crossings = []
    refractory_steps = max(1, int(round(refractory_ms / dt_ms)))
    last_spike = -refractory_steps
    for index in range(1, voltage_mV.shape[0]):
        if index - last_spike < refractory_steps:
            continue
        if voltage_mV[index - 1] < threshold_mV <= voltage_mV[index]:
            crossings.append(index)
            last_spike = index
    return crossings


def _window_stats(sweep: SweepRecording) -> tuple[int, int, float, float]:
    active_window = sweep.protocol.active_window()
    start = active_window[0] if active_window else 0
    stop = active_window[1] if active_window else sweep.voltage_mV.shape[0]
    baseline = float(np.mean(sweep.voltage_mV[:start])) if start > 5 else float(np.mean(sweep.voltage_mV[: max(1, stop // 10)]))
    steady_start = start + int(max(1, (stop - start) * 0.8))
    steady_state = float(np.mean(sweep.voltage_mV[steady_start:stop])) if stop > steady_start else float(np.mean(sweep.voltage_mV[start:stop]))
    return start, stop, baseline, steady_state


def extract_sweep_features(sweep: SweepRecording) -> SweepFeatures:
    start, stop, baseline, steady_state = _window_stats(sweep)
    spikes = detect_spikes(sweep.voltage_mV, sweep.protocol.dt_ms)
    active_duration_ms = max(sweep.protocol.dt_ms, (stop - start) * sweep.protocol.dt_ms)
    spike_times_ms = tuple(index * sweep.protocol.dt_ms for index in spikes if start <= index < stop)
    firing_rate = 1000.0 * len(spike_times_ms) / active_duration_ms
    latency = None
    if spike_times_ms:
        latency = spike_times_ms[0] - (start * sweep.protocol.dt_ms)
    adaptation = None
    if len(spike_times_ms) >= 3:
        intervals = np.diff(spike_times_ms)
        if intervals[0] > 0:
            adaptation = float(intervals[-1] / intervals[0])
    sag_ratio = None
    current_mean = float(np.mean(sweep.protocol.current[start:stop])) if stop > start else 0.0
    if current_mean < 0:
        active_slice = sweep.voltage_mV[start:stop]
        trough = float(np.min(active_slice))
        denominator = baseline - trough
        if abs(denominator) > 1e-6:
            sag_ratio = float((steady_state - trough) / denominator)
    rebound_spikes = tuple(index for index in spikes if current_mean < 0 and index >= stop)
    return SweepFeatures(
        protocol_id=sweep.protocol.protocol_id,
        spike_count=float(len(spike_times_ms)),
        firing_rate_hz=float(firing_rate),
        first_spike_latency_ms=latency,
        adaptation_ratio=adaptation,
        steady_state_voltage_mV=float(steady_state),
        baseline_voltage_mV=float(baseline),
        peak_voltage_mV=float(np.max(sweep.voltage_mV)),
        trough_voltage_mV=float(np.min(sweep.voltage_mV)),
        sag_ratio=sag_ratio,
        rebound_spike_count=float(len(rebound_spikes)),
        subthreshold_deflection_mV=float(steady_state - baseline),
        spike_times_ms=spike_times_ms,
    )


def run_qc(dataset: DatasetBundle) -> dict[str, Any]:
    issues: list[str] = []
    if not dataset.sweeps:
        issues.append("dataset has no sweeps")
    for sweep in dataset.sweeps:
        if sweep.protocol.current.shape != sweep.voltage_mV.shape:
            issues.append(f"{sweep.protocol.protocol_id}: current/voltage shape mismatch")
        if sweep.protocol.dt_ms <= 0:
            issues.append(f"{sweep.protocol.protocol_id}: non-positive dt")
        if not np.all(np.isfinite(sweep.protocol.current)):
            issues.append(f"{sweep.protocol.protocol_id}: non-finite current values")
        if not np.all(np.isfinite(sweep.voltage_mV)):
            issues.append(f"{sweep.protocol.protocol_id}: non-finite voltage values")
    return {"ok": not issues, "issues": tuple(issues)}


def _mean_or_default(values: list[float], default: float) -> float:
    return float(np.mean(values)) if values else default


def _optional_import(name: str) -> Any:
    try:
        module = __import__(name)
    except Exception:
        return None
    return module


def summarize_dataset_features(per_sweep: Mapping[str, SweepFeatures]) -> dict[str, float]:
    spike_counts = [features.spike_count for features in per_sweep.values()]
    firing_rates = [features.firing_rate_hz for features in per_sweep.values()]
    latencies = [features.first_spike_latency_ms for features in per_sweep.values() if features.first_spike_latency_ms is not None]
    adaptation = [features.adaptation_ratio for features in per_sweep.values() if features.adaptation_ratio is not None]
    sag = [features.sag_ratio for features in per_sweep.values() if features.sag_ratio is not None]
    rebound = [features.rebound_spike_count for features in per_sweep.values()]
    subthreshold = [features.subthreshold_deflection_mV for features in per_sweep.values()]
    return {
        "mean_spike_count": _mean_or_default(spike_counts, 0.0),
        "mean_firing_rate_hz": _mean_or_default(firing_rates, 0.0),
        "mean_first_spike_latency_ms": _mean_or_default([float(value) for value in latencies], 0.0),
        "mean_adaptation_ratio": _mean_or_default([float(value) for value in adaptation], 1.0),
        "mean_sag_ratio": _mean_or_default([float(value) for value in sag], 1.0),
        "mean_rebound_spike_count": _mean_or_default(rebound, 0.0),
        "mean_subthreshold_deflection_mV": _mean_or_default(subthreshold, 0.0),
        "num_sweeps": float(len(per_sweep)),
    }


def _external_feature_status(dataset: DatasetBundle) -> dict[str, Any]:
    status: dict[str, Any] = {}
    efel = _optional_import("efel")
    ipfx = _optional_import("ipfx")
    status["efel"] = {"available": efel is not None}
    status["ipfx"] = {"available": ipfx is not None}
    if efel is not None:
        status["efel"]["note"] = "Installed. The built-in extractor remains the default in this MVP."
    if ipfx is not None:
        status["ipfx"]["note"] = "Installed. The built-in extractor remains the default in this MVP."
    status["dataset_source"] = dataset.source
    return status


def extract_dataset_features(dataset: DatasetBundle) -> DatasetFeatures:
    qc = run_qc(dataset)
    per_sweep = {sweep.protocol.protocol_id: extract_sweep_features(sweep) for sweep in dataset.sweeps}
    summary = summarize_dataset_features(per_sweep)
    external = _external_feature_status(dataset)
    return DatasetFeatures(per_sweep=per_sweep, summary=summary, qc=qc, external=external)
