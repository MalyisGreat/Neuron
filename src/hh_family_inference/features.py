from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .ir import DatasetBundle, SweepRecording


@dataclass(frozen=True)
class SpikeEvent:
    threshold_index: int
    peak_index: int
    fast_trough_index: int | None
    threshold_mV: float
    peak_mV: float
    fast_trough_mV: float | None
    half_width_ms: float | None
    upstroke_downstroke_ratio: float | None


@dataclass(frozen=True)
class SweepFeatures:
    protocol_id: str
    sweep_id: str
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
    ap_threshold_mV: float | None = None
    ap_width_ms: float | None = None
    fast_trough_mV: float | None = None
    mean_isi_ms: float | None = None
    cv_isi: float | None = None
    upstroke_downstroke_ratio: float | None = None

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
            "ap_threshold_mV": float(self.ap_threshold_mV or 0.0),
            "ap_width_ms": float(self.ap_width_ms or 0.0),
            "fast_trough_mV": float(self.fast_trough_mV or 0.0),
            "mean_isi_ms": float(self.mean_isi_ms or 0.0),
            "cv_isi": float(self.cv_isi or 0.0),
            "upstroke_downstroke_ratio": float(self.upstroke_downstroke_ratio or 0.0),
        }


@dataclass(frozen=True)
class DatasetFeatures:
    per_sweep: Mapping[str, SweepFeatures]
    summary: Mapping[str, float]
    qc: Mapping[str, Any]
    external: Mapping[str, Any]


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or values.size < window:
        return np.asarray(values, dtype=np.float64)
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(values, kernel, mode="same")


def _smooth_trace(voltage_mV: np.ndarray, dt_ms: float) -> np.ndarray:
    window = max(1, int(round(0.25 / max(1e-6, dt_ms))))
    if window % 2 == 0:
        window += 1
    window = min(window, 9)
    return _moving_average(np.asarray(voltage_mV, dtype=np.float64), window)


def _crossing_position(values: np.ndarray, level: float, start: int, stop: int, *, rising: bool) -> float | None:
    if stop <= start:
        return None
    if rising:
        indices = range(max(1, start), stop + 1)
        predicate = lambda left, right: left < level <= right
    else:
        indices = range(max(1, start), stop + 1)
        predicate = lambda left, right: left >= level > right
    for index in indices:
        left = float(values[index - 1])
        right = float(values[index])
        if not predicate(left, right):
            continue
        delta = right - left
        if abs(delta) <= 1e-9:
            return float(index)
        fraction = (level - left) / delta
        return float(index - 1) + float(np.clip(fraction, 0.0, 1.0))
    return None


def _half_width_ms(
    voltage_mV: np.ndarray,
    dt_ms: float,
    threshold_index: int,
    peak_index: int,
    fast_trough_index: int | None,
    threshold_mV: float,
    peak_mV: float,
) -> float | None:
    if peak_index <= threshold_index:
        return None
    half_level = threshold_mV + 0.5 * (peak_mV - threshold_mV)
    left = _crossing_position(voltage_mV, half_level, threshold_index, peak_index, rising=True)
    right_stop = fast_trough_index if fast_trough_index is not None else min(voltage_mV.shape[0] - 1, peak_index + 1)
    right = _crossing_position(voltage_mV, half_level, peak_index + 1, right_stop, rising=False)
    if left is None or right is None or right <= left:
        return None
    return float((right - left) * dt_ms)


def detect_spike_events(
    voltage_mV: np.ndarray,
    dt_ms: float,
    *,
    dvdt_threshold_mV_ms: float = 20.0,
    threshold_fraction: float = 0.05,
    threshold_floor_mV_ms: float = 5.0,
    refractory_ms: float = 1.5,
    min_peak_mV: float = -30.0,
    min_threshold_to_peak_mV: float = 2.0,
    max_threshold_to_peak_ms: float = 3.0,
    fast_trough_window_ms: float = 8.0,
) -> tuple[SpikeEvent, ...]:
    values = np.asarray(voltage_mV, dtype=np.float64)
    if values.shape[0] < 5:
        return ()
    smooth = _smooth_trace(values, dt_ms)
    dvdt = np.gradient(smooth, max(1e-6, dt_ms))
    refractory_steps = max(1, int(round(refractory_ms / max(1e-6, dt_ms))))
    max_peak_window_steps = max(2, int(round(max_threshold_to_peak_ms / max(1e-6, dt_ms))))
    fast_trough_steps = max(3, int(round(fast_trough_window_ms / max(1e-6, dt_ms))))
    threshold_crossings = np.flatnonzero((dvdt[1:] >= dvdt_threshold_mV_ms) & (dvdt[:-1] < dvdt_threshold_mV_ms)) + 1
    events: list[SpikeEvent] = []
    last_threshold = -refractory_steps
    for onset in threshold_crossings:
        if onset - last_threshold < refractory_steps:
            continue
        peak_stop = min(values.shape[0], onset + max_peak_window_steps)
        if peak_stop - onset < 2:
            continue
        local_peak_offset = int(np.argmax(values[onset:peak_stop]))
        peak_index = onset + local_peak_offset
        peak_mV = float(values[peak_index])
        if peak_mV < min_peak_mV:
            continue
        local_dvdt_peak = float(np.max(dvdt[max(0, onset - 1) : peak_index + 1]))
        threshold_dvdt = max(threshold_floor_mV_ms, threshold_fraction * local_dvdt_peak)
        threshold_index = onset
        for index in range(peak_index, max(0, onset - 1), -1):
            if dvdt[index - 1] <= threshold_dvdt:
                threshold_index = index
                break
        threshold_mV = float(values[threshold_index])
        if peak_mV - threshold_mV < min_threshold_to_peak_mV:
            continue
        if (peak_index - threshold_index) * dt_ms > max_threshold_to_peak_ms:
            continue
        fast_trough_stop = min(values.shape[0], peak_index + fast_trough_steps)
        fast_trough_index = None
        fast_trough_mV = None
        if fast_trough_stop - peak_index >= 2:
            trough_offset = int(np.argmin(values[peak_index:fast_trough_stop]))
            fast_trough_index = peak_index + trough_offset
            fast_trough_mV = float(values[fast_trough_index])
        upstroke = float(np.max(dvdt[max(0, threshold_index - 1) : peak_index + 1]))
        downstroke = 0.0
        if fast_trough_index is not None and fast_trough_index > peak_index:
            downstroke = float(abs(np.min(dvdt[peak_index:fast_trough_index + 1])))
        ratio = None if downstroke <= 1e-6 else float(upstroke / downstroke)
        half_width_ms = _half_width_ms(
            values,
            dt_ms,
            threshold_index,
            peak_index,
            fast_trough_index,
            threshold_mV,
            peak_mV,
        )
        events.append(
            SpikeEvent(
                threshold_index=int(threshold_index),
                peak_index=int(peak_index),
                fast_trough_index=None if fast_trough_index is None else int(fast_trough_index),
                threshold_mV=threshold_mV,
                peak_mV=peak_mV,
                fast_trough_mV=fast_trough_mV,
                half_width_ms=half_width_ms,
                upstroke_downstroke_ratio=ratio,
            )
        )
        last_threshold = threshold_index
    return tuple(events)


def detect_spikes(voltage_mV: np.ndarray, dt_ms: float) -> list[int]:
    return [event.threshold_index for event in detect_spike_events(voltage_mV, dt_ms)]


def _window_stats(sweep: SweepRecording) -> tuple[int, int, float, float]:
    active_window = sweep.protocol.active_window()
    start = active_window[0] if active_window else 0
    stop = active_window[1] if active_window else sweep.voltage_mV.shape[0]
    baseline_slice = sweep.voltage_mV[:start] if start > 5 else sweep.voltage_mV[: max(1, stop // 10)]
    baseline = float(np.mean(baseline_slice))
    steady_start = start + int(max(1, (stop - start) * 0.8))
    steady_slice = sweep.voltage_mV[steady_start:stop] if stop > steady_start else sweep.voltage_mV[start:stop]
    steady_state = float(np.mean(steady_slice))
    return start, stop, baseline, steady_state


def _split_spike_events(
    sweep: SweepRecording,
    events: tuple[SpikeEvent, ...],
    start: int,
    stop: int,
) -> tuple[tuple[SpikeEvent, ...], tuple[SpikeEvent, ...]]:
    current = np.asarray(sweep.protocol.current, dtype=np.float64)
    current_mean = float(np.mean(current[start:stop])) if stop > start else 0.0
    active_current_max = float(np.max(current[start:stop])) if stop > start else 0.0
    hyperpolarizing_only = current_mean < -1e-9 and active_current_max <= 1e-9
    rebound_stop = min(current.shape[0], stop + int(round(80.0 / max(1e-6, sweep.protocol.dt_ms))))
    release_buffer = int(round(2.5 / max(1e-6, sweep.protocol.dt_ms)))
    active_events: list[SpikeEvent] = []
    rebound_events: list[SpikeEvent] = []
    for event in events:
        index = event.threshold_index
        if start <= index < stop:
            if hyperpolarizing_only and event.peak_index >= stop and event.threshold_index >= max(start, stop - release_buffer):
                rebound_events.append(event)
            elif not hyperpolarizing_only:
                active_events.append(event)
        elif hyperpolarizing_only and stop <= index < rebound_stop:
            rebound_events.append(event)
    if start >= stop:
        active_events = list(events)
    return tuple(active_events), tuple(rebound_events)


def extract_sweep_features(sweep: SweepRecording) -> SweepFeatures:
    start, stop, baseline, steady_state = _window_stats(sweep)
    events = detect_spike_events(sweep.voltage_mV, sweep.protocol.dt_ms)
    active_events, rebound_events = _split_spike_events(sweep, events, start, stop)
    active_duration_ms = max(sweep.protocol.dt_ms, (stop - start) * sweep.protocol.dt_ms)
    spike_times_ms = tuple(event.threshold_index * sweep.protocol.dt_ms for event in active_events)
    firing_rate = 1000.0 * len(spike_times_ms) / active_duration_ms
    latency = None
    if spike_times_ms:
        latency = float(spike_times_ms[0] - (start * sweep.protocol.dt_ms))
    adaptation = None
    mean_isi_ms = None
    cv_isi = None
    if len(spike_times_ms) >= 2:
        intervals = np.diff(spike_times_ms)
        mean_isi_ms = float(np.mean(intervals))
        if np.mean(intervals) > 1e-6:
            cv_isi = float(np.std(intervals) / np.mean(intervals))
        if len(intervals) >= 2 and intervals[0] > 1e-6:
            adaptation = float(intervals[-1] / intervals[0])
    sag_ratio = None
    current_mean = float(np.mean(sweep.protocol.current[start:stop])) if stop > start else 0.0
    if current_mean < 0:
        active_slice = sweep.voltage_mV[start:stop]
        trough = float(np.min(active_slice))
        denominator = baseline - trough
        if abs(denominator) > 1e-6:
            sag_ratio = float((steady_state - trough) / denominator)
    representative = active_events[0] if active_events else (rebound_events[0] if rebound_events else (events[0] if events else None))
    ap_threshold_mV = representative.threshold_mV if representative is not None else None
    ap_width_ms = representative.half_width_ms if representative is not None else None
    fast_trough_mV = representative.fast_trough_mV if representative is not None else None
    upstroke_downstroke_ratio = representative.upstroke_downstroke_ratio if representative is not None else None
    peak_voltage_mV = representative.peak_mV if representative is not None else float(np.max(sweep.voltage_mV))
    return SweepFeatures(
        protocol_id=sweep.protocol.protocol_id,
        sweep_id=sweep.key,
        spike_count=float(len(active_events)),
        firing_rate_hz=float(firing_rate),
        first_spike_latency_ms=latency,
        adaptation_ratio=adaptation,
        steady_state_voltage_mV=float(steady_state),
        baseline_voltage_mV=float(baseline),
        peak_voltage_mV=float(peak_voltage_mV),
        trough_voltage_mV=float(np.min(sweep.voltage_mV)),
        sag_ratio=sag_ratio,
        rebound_spike_count=float(len(rebound_events)),
        subthreshold_deflection_mV=float(steady_state - baseline),
        spike_times_ms=spike_times_ms,
        ap_threshold_mV=ap_threshold_mV,
        ap_width_ms=ap_width_ms,
        fast_trough_mV=fast_trough_mV,
        mean_isi_ms=mean_isi_ms,
        cv_isi=cv_isi,
        upstroke_downstroke_ratio=upstroke_downstroke_ratio,
    )


def run_qc(dataset: DatasetBundle) -> dict[str, Any]:
    issues: list[str] = []
    protocol_id_counts: dict[str, int] = {}
    for sweep in dataset.sweeps:
        protocol_id_counts[sweep.protocol.protocol_id] = protocol_id_counts.get(sweep.protocol.protocol_id, 0) + 1
    if not dataset.sweeps:
        issues.append("dataset has no sweeps")
    for sweep in dataset.sweeps:
        if sweep.protocol.current.shape != sweep.voltage_mV.shape:
            issues.append(f"{sweep.key}: current/voltage shape mismatch")
        if sweep.protocol.dt_ms <= 0:
            issues.append(f"{sweep.key}: non-positive dt")
        if not np.all(np.isfinite(sweep.protocol.current)):
            issues.append(f"{sweep.key}: non-finite current values")
        if not np.all(np.isfinite(sweep.voltage_mV)):
            issues.append(f"{sweep.key}: non-finite voltage values")
    repeated_protocol_ids = tuple(sorted(protocol_id for protocol_id, count in protocol_id_counts.items() if count > 1))
    return {"ok": not issues, "issues": tuple(issues), "repeated_protocol_ids": repeated_protocol_ids}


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
    ap_width = [features.ap_width_ms for features in per_sweep.values() if features.ap_width_ms is not None]
    mean_isi = [features.mean_isi_ms for features in per_sweep.values() if features.mean_isi_ms is not None]
    cv_isi = [features.cv_isi for features in per_sweep.values() if features.cv_isi is not None]
    threshold = [features.ap_threshold_mV for features in per_sweep.values() if features.ap_threshold_mV is not None]
    return {
        "mean_spike_count": _mean_or_default(spike_counts, 0.0),
        "mean_firing_rate_hz": _mean_or_default(firing_rates, 0.0),
        "mean_first_spike_latency_ms": _mean_or_default([float(value) for value in latencies], 0.0),
        "mean_adaptation_ratio": _mean_or_default([float(value) for value in adaptation], 1.0),
        "mean_sag_ratio": _mean_or_default([float(value) for value in sag], 1.0),
        "mean_rebound_spike_count": _mean_or_default(rebound, 0.0),
        "mean_subthreshold_deflection_mV": _mean_or_default(subthreshold, 0.0),
        "mean_ap_width_ms": _mean_or_default([float(value) for value in ap_width], 0.0),
        "mean_mean_isi_ms": _mean_or_default([float(value) for value in mean_isi], 0.0),
        "mean_cv_isi": _mean_or_default([float(value) for value in cv_isi], 0.0),
        "mean_ap_threshold_mV": _mean_or_default([float(value) for value in threshold], 0.0),
        "num_sweeps": float(len(per_sweep)),
    }


def _external_feature_status(dataset: DatasetBundle) -> dict[str, Any]:
    status: dict[str, Any] = {}
    efel = _optional_import("efel")
    ipfx = _optional_import("ipfx")
    status["efel"] = {"available": efel is not None}
    status["ipfx"] = {"available": ipfx is not None}
    if efel is not None:
        status["efel"]["note"] = "Installed. The built-in extractor is an Allen-inspired fallback for environments without eFEL/IPFX."
    if ipfx is not None:
        status["ipfx"]["note"] = "Installed. The built-in extractor is an Allen-inspired fallback for environments without eFEL/IPFX."
    status["dataset_source"] = dataset.source
    return status


def extract_dataset_features(dataset: DatasetBundle) -> DatasetFeatures:
    qc = run_qc(dataset)
    per_sweep = {sweep.key: extract_sweep_features(sweep) for sweep in dataset.sweeps}
    summary = summarize_dataset_features(per_sweep)
    external = _external_feature_status(dataset)
    return DatasetFeatures(per_sweep=per_sweep, summary=summary, qc=qc, external=external)
