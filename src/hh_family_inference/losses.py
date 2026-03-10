from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .features import SweepFeatures, extract_sweep_features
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
    heldout: float


@dataclass(frozen=True)
class LossWeights:
    waveform: float = 1.0
    spike_timing: float = 2.0
    feature: float = 4.0
    subthreshold: float = 0.75
    derivative: float = 0.0
    alignment: float = 0.0
    sparsity: float = 1.0


def huber_waveform_loss(target: np.ndarray, prediction: np.ndarray, delta: float = 5.0) -> float:
    error = prediction - target
    abs_error = np.abs(error)
    quadratic = np.minimum(abs_error, delta)
    linear = abs_error - quadratic
    return float(np.mean(0.5 * quadratic**2 + delta * linear))


def spike_timing_loss(target_spike_times_ms: tuple[float, ...], predicted_spike_times_ms: tuple[float, ...]) -> float:
    if not target_spike_times_ms and not predicted_spike_times_ms:
        return 0.0
    if not target_spike_times_ms or not predicted_spike_times_ms:
        return float(abs(len(target_spike_times_ms) - len(predicted_spike_times_ms)) + 5.0)
    count_penalty = float(abs(len(target_spike_times_ms) - len(predicted_spike_times_ms)) * 2.0)
    pair_count = min(len(target_spike_times_ms), len(predicted_spike_times_ms))
    timing_penalty = 0.0
    for index in range(pair_count):
        timing_penalty += abs(target_spike_times_ms[index] - predicted_spike_times_ms[index])
    return count_penalty + timing_penalty / pair_count


def feature_loss(target: SweepFeatures, predicted: SweepFeatures) -> float:
    scales = {
        "spike_count": 2.0,
        "firing_rate_hz": 20.0,
        "first_spike_latency_ms": 20.0,
        "adaptation_ratio": 0.5,
        "steady_state_voltage_mV": 8.0,
        "sag_ratio": 0.25,
        "rebound_spike_count": 1.5,
        "subthreshold_deflection_mV": 8.0,
    }
    error = 0.0
    comparisons = [
        ("spike_count", target.spike_count, predicted.spike_count),
        ("firing_rate_hz", target.firing_rate_hz, predicted.firing_rate_hz),
        ("first_spike_latency_ms", target.first_spike_latency_ms or 0.0, predicted.first_spike_latency_ms or 0.0),
        ("adaptation_ratio", target.adaptation_ratio or 1.0, predicted.adaptation_ratio or 1.0),
        ("steady_state_voltage_mV", target.steady_state_voltage_mV, predicted.steady_state_voltage_mV),
        ("sag_ratio", target.sag_ratio or 1.0, predicted.sag_ratio or 1.0),
        ("rebound_spike_count", target.rebound_spike_count, predicted.rebound_spike_count),
        ("subthreshold_deflection_mV", target.subthreshold_deflection_mV, predicted.subthreshold_deflection_mV),
    ]
    for key, target_value, predicted_value in comparisons:
        error += abs(target_value - predicted_value) / scales[key]
    return float(error / len(comparisons))


def subthreshold_window_loss(target_sweep: SweepRecording, predicted_voltage_mV: np.ndarray) -> float:
    active_window = target_sweep.protocol.active_window()
    if not active_window:
        return huber_waveform_loss(target_sweep.voltage_mV, predicted_voltage_mV)
    start, stop = active_window
    if start >= stop:
        return 0.0
    target_window = target_sweep.voltage_mV[start:stop]
    predicted_window = predicted_voltage_mV[start:stop]
    non_spiking_mask = target_window < 0.0
    if not np.any(non_spiking_mask):
        return 0.0
    return huber_waveform_loss(target_window[non_spiking_mask], predicted_window[non_spiking_mask], delta=3.0)


def derivative_waveform_loss(target_sweep: SweepRecording, predicted_voltage_mV: np.ndarray) -> float:
    if target_sweep.voltage_mV.shape[0] < 3:
        return 0.0
    dt_ms = max(1e-6, float(target_sweep.protocol.dt_ms))
    target_dvdt = np.diff(target_sweep.voltage_mV) / dt_ms
    predicted_dvdt = np.diff(predicted_voltage_mV) / dt_ms
    return huber_waveform_loss(target_dvdt, predicted_dvdt, delta=15.0)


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


def compare_sweep(
    target_sweep: SweepRecording,
    predicted_voltage_mV: np.ndarray,
    parameters: Mapping[str, float],
    *,
    target_features: SweepFeatures | None = None,
    weights: LossWeights | None = None,
) -> LossBreakdown:
    resolved_weights = weights or LossWeights()
    predicted_sweep = SweepRecording(protocol=target_sweep.protocol, voltage_mV=predicted_voltage_mV)
    resolved_target_features = target_features or extract_sweep_features(target_sweep)
    predicted_features = extract_sweep_features(predicted_sweep)
    waveform = huber_waveform_loss(target_sweep.voltage_mV, predicted_voltage_mV)
    spike = spike_timing_loss(resolved_target_features.spike_times_ms, predicted_features.spike_times_ms)
    features = feature_loss(resolved_target_features, predicted_features)
    subthreshold = subthreshold_window_loss(target_sweep, predicted_voltage_mV)
    derivative = derivative_waveform_loss(target_sweep, predicted_voltage_mV)
    alignment = alignment_window_loss(target_sweep, predicted_voltage_mV)
    sparsity = sparsity_penalty(parameters)
    total = (
        resolved_weights.waveform * waveform
        + resolved_weights.spike_timing * spike
        + resolved_weights.feature * features
        + resolved_weights.subthreshold * subthreshold
        + resolved_weights.derivative * derivative
        + resolved_weights.alignment * alignment
        + resolved_weights.sparsity * sparsity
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
        heldout=heldout,
    )
