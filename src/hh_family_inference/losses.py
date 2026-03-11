from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .features import SweepFeatures, detect_spike_events, extract_sweep_features
from .ir import SweepRecording


@dataclass(frozen=True)
class LossBreakdown:
    total: float
    waveform: float
    feature: float
    spike_timing: float
    subthreshold: float
    derivative: float
    alignment: float
    sparsity: float
    pathology: float
    heldout: float


@dataclass(frozen=True)
class LossWeights:
    waveform: float = 0.8
    spike_timing: float = 2.2
    feature: float = 3.2
    subthreshold: float = 1.0
    derivative: float = 0.15
    alignment: float = 0.45
    sparsity: float = 0.5
    pathology: float = 1.5


def huber_waveform_loss(target: np.ndarray, prediction: np.ndarray, delta: float = 5.0) -> float:
    error = prediction - target
    abs_error = np.abs(error)
    quadratic = np.minimum(abs_error, delta)
    linear = abs_error - quadratic
    return float(np.mean(0.5 * quadratic**2 + delta * linear))


def weighted_huber_waveform_loss(
    target: np.ndarray,
    prediction: np.ndarray,
    weights: np.ndarray,
    *,
    delta: float = 5.0,
) -> float:
    if target.size == 0:
        return 0.0
    error = prediction - target
    abs_error = np.abs(error)
    quadratic = np.minimum(abs_error, delta)
    linear = abs_error - quadratic
    per_point = 0.5 * quadratic**2 + delta * linear
    safe_weights = np.asarray(weights, dtype=np.float64)
    total_weight = float(np.sum(safe_weights))
    if total_weight <= 1e-9:
        return float(np.mean(per_point))
    return float(np.sum(per_point * safe_weights) / total_weight)


def spike_timing_loss(
    target_spike_times_ms: tuple[float, ...],
    predicted_spike_times_ms: tuple[float, ...],
    *,
    insertion_cost: float = 2.0,
    match_scale_ms: float = 5.0,
) -> float:
    target = tuple(float(value) for value in target_spike_times_ms)
    predicted = tuple(float(value) for value in predicted_spike_times_ms)
    if not target and not predicted:
        return 0.0
    rows = len(target) + 1
    cols = len(predicted) + 1
    cost = np.full((rows, cols), np.inf, dtype=np.float64)
    cost[0, 0] = 0.0
    for index in range(1, rows):
        cost[index, 0] = index * insertion_cost
    for index in range(1, cols):
        cost[0, index] = index * insertion_cost
    for i in range(1, rows):
        for j in range(1, cols):
            match = cost[i - 1, j - 1] + abs(target[i - 1] - predicted[j - 1]) / max(1e-6, match_scale_ms)
            delete = cost[i - 1, j] + insertion_cost
            insert = cost[i, j - 1] + insertion_cost
            cost[i, j] = min(match, delete, insert)
    return float(cost[-1, -1] / max(1, max(len(target), len(predicted))))


def _masked_feature_error(target_value: float | None, predicted_value: float | None, scale: float, *, missing_penalty: float = 1.5) -> float | None:
    if target_value is None and predicted_value is None:
        return None
    if target_value is None:
        return 0.0
    if predicted_value is None:
        return float(missing_penalty)
    return float(abs(target_value - predicted_value) / max(1e-6, scale))


def feature_loss(target: SweepFeatures, predicted: SweepFeatures) -> float:
    comparisons = (
        _masked_feature_error(target.spike_count, predicted.spike_count, 1.0),
        _masked_feature_error(target.firing_rate_hz, predicted.firing_rate_hz, 18.0),
        _masked_feature_error(target.first_spike_latency_ms, predicted.first_spike_latency_ms, 12.0),
        _masked_feature_error(target.adaptation_ratio, predicted.adaptation_ratio, 0.25),
        _masked_feature_error(target.steady_state_voltage_mV, predicted.steady_state_voltage_mV, 6.0),
        _masked_feature_error(target.sag_ratio, predicted.sag_ratio, 0.15),
        _masked_feature_error(target.rebound_spike_count, predicted.rebound_spike_count, 1.0),
        _masked_feature_error(target.subthreshold_deflection_mV, predicted.subthreshold_deflection_mV, 5.0),
        _masked_feature_error(target.ap_threshold_mV, predicted.ap_threshold_mV, 6.0),
        _masked_feature_error(target.ap_width_ms, predicted.ap_width_ms, 0.4),
        _masked_feature_error(target.fast_trough_mV, predicted.fast_trough_mV, 6.0),
        _masked_feature_error(target.mean_isi_ms, predicted.mean_isi_ms, 18.0),
        _masked_feature_error(target.cv_isi, predicted.cv_isi, 0.25),
        _masked_feature_error(target.upstroke_downstroke_ratio, predicted.upstroke_downstroke_ratio, 0.35),
    )
    resolved = [value for value in comparisons if value is not None]
    if not resolved:
        return 0.0
    return float(np.mean(resolved))


def subthreshold_window_loss(target_sweep: SweepRecording, predicted_voltage_mV: np.ndarray) -> float:
    target = np.asarray(target_sweep.voltage_mV, dtype=np.float64)
    prediction = np.asarray(predicted_voltage_mV, dtype=np.float64)
    if target.shape != prediction.shape:
        return float(np.inf)
    mask = np.ones(target.shape[0], dtype=bool)
    active_window = target_sweep.protocol.active_window()
    if active_window:
        start, stop = active_window
        mask[:] = False
        mask[start:stop] = True
        onset_stop = min(stop, start + int(round(5.0 / max(1e-6, target_sweep.protocol.dt_ms))))
    else:
        start = 0
        stop = target.shape[0]
        onset_stop = min(stop, int(round(5.0 / max(1e-6, target_sweep.protocol.dt_ms))))
    target_events = detect_spike_events(target, target_sweep.protocol.dt_ms)
    exclusion = int(round(2.5 / max(1e-6, target_sweep.protocol.dt_ms)))
    for event in target_events:
        left = max(0, event.threshold_index - exclusion)
        right = min(target.shape[0], (event.fast_trough_index or event.peak_index) + exclusion)
        mask[left:right] = False
    if not np.any(mask):
        return 0.0
    weights = np.ones(mask.sum(), dtype=np.float64)
    if onset_stop > start:
        onset_mask = np.zeros(target.shape[0], dtype=bool)
        onset_mask[start:onset_stop] = True
        onset_mask &= mask
        weights[np.flatnonzero(onset_mask[mask])] = 2.0
    return weighted_huber_waveform_loss(target[mask], prediction[mask], weights, delta=3.0)


def derivative_waveform_loss(target_sweep: SweepRecording, predicted_voltage_mV: np.ndarray) -> float:
    if target_sweep.voltage_mV.shape[0] < 3:
        return 0.0
    dt_ms = max(1e-6, float(target_sweep.protocol.dt_ms))
    target_dvdt = np.gradient(target_sweep.voltage_mV, dt_ms)
    predicted_dvdt = np.gradient(predicted_voltage_mV, dt_ms)
    return huber_waveform_loss(target_dvdt, predicted_dvdt, delta=20.0)


def alignment_window_loss(
    target_sweep: SweepRecording,
    predicted_voltage_mV: np.ndarray,
    *,
    pad_ms: float = 5.0,
    max_points: int = 192,
) -> float:
    active_window = target_sweep.protocol.active_window()
    if not active_window:
        return 0.0
    start, stop = active_window
    pad = int(round(pad_ms / max(1e-6, target_sweep.protocol.dt_ms)))
    start = max(0, start - pad)
    stop = min(target_sweep.voltage_mV.shape[0], stop + pad)
    if stop - start < 4:
        return 0.0
    target_window = _downsample_for_alignment(target_sweep.voltage_mV[start:stop], max_points)
    predicted_window = _downsample_for_alignment(predicted_voltage_mV[start:stop], max_points)
    baseline = float(np.mean(target_sweep.voltage_mV[:start])) if start > 5 else float(np.mean(target_window))
    target_window = target_window - baseline
    predicted_window = predicted_window - baseline
    scale = max(5.0, float(np.std(target_window)), float(np.std(predicted_window)))
    return _dtw_mean_absolute(target_window / scale, predicted_window / scale)


def _downsample_for_alignment(values: np.ndarray, max_points: int) -> np.ndarray:
    if values.shape[0] <= max_points:
        return np.asarray(values, dtype=np.float64)
    indices = np.linspace(0, values.shape[0] - 1, max_points, dtype=np.int64)
    return np.asarray(values[indices], dtype=np.float64)


def _dtw_mean_absolute(target: np.ndarray, prediction: np.ndarray) -> float:
    n = target.shape[0]
    m = prediction.shape[0]
    cost = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    steps = np.zeros((n + 1, m + 1), dtype=np.float64)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            local = abs(target[i - 1] - prediction[j - 1])
            candidates = (
                (cost[i - 1, j], steps[i - 1, j]),
                (cost[i, j - 1], steps[i, j - 1]),
                (cost[i - 1, j - 1], steps[i - 1, j - 1]),
            )
            prev_cost, prev_steps = min(candidates, key=lambda item: item[0])
            cost[i, j] = local + prev_cost
            steps[i, j] = prev_steps + 1.0
    if steps[n, m] <= 0:
        return 0.0
    return float(cost[n, m] / steps[n, m])


def sparsity_penalty(parameters: Mapping[str, float]) -> float:
    penalty = 0.0
    for name, value in parameters.items():
        if not name.startswith("gbar_"):
            continue
        penalty += min(1.0, float(value) / 50.0)
    return 0.05 * penalty


def pathology_penalty(
    target_sweep: SweepRecording,
    predicted_voltage_mV: np.ndarray,
    target_features: SweepFeatures,
    predicted_features: SweepFeatures,
) -> float:
    penalty = 0.0
    active_window = target_sweep.protocol.active_window()
    start = active_window[0] if active_window else 0
    target_events = detect_spike_events(target_sweep.voltage_mV, target_sweep.protocol.dt_ms)
    predicted_events = detect_spike_events(predicted_voltage_mV, target_sweep.protocol.dt_ms)
    target_baseline_spikes = sum(1 for event in target_events if event.threshold_index < start)
    predicted_baseline_spikes = sum(1 for event in predicted_events if event.threshold_index < start)
    penalty += abs(predicted_baseline_spikes - target_baseline_spikes) * 0.75
    if target_features.spike_count > 0 and predicted_features.spike_count <= 0:
        penalty += 2.0
    if target_features.spike_count <= 0 < predicted_features.spike_count:
        penalty += 1.0
    if target_features.steady_state_voltage_mV < -35.0 and predicted_features.steady_state_voltage_mV > -20.0:
        penalty += 1.5
    safety_hits = np.mean((predicted_voltage_mV >= 79.5) | (predicted_voltage_mV <= -119.5))
    penalty += float(3.0 * safety_hits)
    return float(penalty)


def compare_sweep(
    target_sweep: SweepRecording,
    predicted_voltage_mV: np.ndarray,
    parameters: Mapping[str, float],
    *,
    target_features: SweepFeatures | None = None,
    weights: LossWeights | None = None,
) -> LossBreakdown:
    resolved_weights = weights or LossWeights()
    predicted_sweep = SweepRecording(
        protocol=target_sweep.protocol,
        voltage_mV=np.asarray(predicted_voltage_mV, dtype=np.float64),
        recording_site=target_sweep.recording_site,
        metadata=target_sweep.metadata,
        sweep_id=target_sweep.sweep_id,
    )
    resolved_target_features = target_features or extract_sweep_features(target_sweep)
    predicted_features = extract_sweep_features(predicted_sweep)
    waveform = huber_waveform_loss(target_sweep.voltage_mV, predicted_voltage_mV)
    spike = spike_timing_loss(resolved_target_features.spike_times_ms, predicted_features.spike_times_ms)
    features = feature_loss(resolved_target_features, predicted_features)
    subthreshold = subthreshold_window_loss(target_sweep, predicted_voltage_mV)
    derivative = derivative_waveform_loss(target_sweep, predicted_voltage_mV)
    alignment = alignment_window_loss(target_sweep, predicted_voltage_mV)
    sparsity = sparsity_penalty(parameters)
    pathology = pathology_penalty(target_sweep, predicted_voltage_mV, resolved_target_features, predicted_features)
    total = (
        resolved_weights.waveform * waveform
        + resolved_weights.spike_timing * spike
        + resolved_weights.feature * features
        + resolved_weights.subthreshold * subthreshold
        + resolved_weights.derivative * derivative
        + resolved_weights.alignment * alignment
        + resolved_weights.sparsity * sparsity
        + resolved_weights.pathology * pathology
    )
    return LossBreakdown(
        total=float(total),
        waveform=float(waveform),
        feature=float(features),
        spike_timing=float(spike),
        subthreshold=float(subthreshold),
        derivative=float(derivative),
        alignment=float(alignment),
        sparsity=float(sparsity),
        pathology=float(pathology),
        heldout=0.0,
    )


def aggregate_breakdowns(breakdowns: list[LossBreakdown], heldout_weight: float = 1.0) -> LossBreakdown:
    if not breakdowns:
        return LossBreakdown(
            total=0.0,
            waveform=0.0,
            feature=0.0,
            spike_timing=0.0,
            subthreshold=0.0,
            derivative=0.0,
            alignment=0.0,
            sparsity=0.0,
            pathology=0.0,
            heldout=0.0,
        )
    mean = lambda values: float(np.mean(values))
    heldout = mean([breakdown.heldout for breakdown in breakdowns])
    total = mean([breakdown.total for breakdown in breakdowns]) + heldout_weight * heldout
    return LossBreakdown(
        total=total,
        waveform=mean([breakdown.waveform for breakdown in breakdowns]),
        feature=mean([breakdown.feature for breakdown in breakdowns]),
        spike_timing=mean([breakdown.spike_timing for breakdown in breakdowns]),
        subthreshold=mean([breakdown.subthreshold for breakdown in breakdowns]),
        derivative=mean([breakdown.derivative for breakdown in breakdowns]),
        alignment=mean([breakdown.alignment for breakdown in breakdowns]),
        sparsity=mean([breakdown.sparsity for breakdown in breakdowns]),
        pathology=mean([breakdown.pathology for breakdown in breakdowns]),
        heldout=heldout,
    )
