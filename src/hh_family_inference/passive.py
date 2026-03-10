from __future__ import annotations

from dataclasses import dataclass
import statistics
from typing import Mapping

import numpy as np

from .features import detect_spikes
from .ir import ParameterSpec, SweepRecording


@dataclass(frozen=True)
class PassiveEstimate:
    parameters: Mapping[str, float]
    source_protocol_ids: tuple[str, ...]
    per_sweep: tuple[Mapping[str, float], ...]


def estimate_passive_parameters(
    sweeps: tuple[SweepRecording, ...],
    parameter_specs: tuple[ParameterSpec, ...],
) -> PassiveEstimate | None:
    spec_by_name = {spec.name: spec for spec in parameter_specs}
    if not {"gbar_leak_soma", "e_leak_mV", "cm_uF_cm2"}.issubset(spec_by_name):
        return None
    estimates: list[dict[str, float]] = []
    for sweep in sweeps:
        segment = _primary_negative_segment(sweep.protocol.current)
        if segment is None:
            continue
        start, stop = segment
        if stop - start < 5:
            continue
        segment_voltage = sweep.voltage_mV[start:stop]
        segment_current = sweep.protocol.current[start:stop]
        if detect_spikes(segment_voltage, sweep.protocol.dt_ms):
            continue
        baseline_start = max(0, start - max(10, (stop - start) // 4))
        baseline_voltage = float(np.mean(sweep.voltage_mV[baseline_start:start])) if start > baseline_start else float(segment_voltage[0])
        steady_start = start + int(max(1, (stop - start) * 0.8))
        steady_voltage = float(np.mean(sweep.voltage_mV[steady_start:stop]))
        mean_current = float(np.mean(segment_current))
        delta_v = steady_voltage - baseline_voltage
        if mean_current >= -1e-6 or abs(delta_v) < 1e-6:
            continue
        gbar = mean_current / delta_v
        if not np.isfinite(gbar) or gbar <= 0:
            continue
        tau_ms = _estimate_tau_ms(segment_voltage, sweep.protocol.dt_ms, baseline_voltage, steady_voltage)
        if tau_ms is None or tau_ms <= 0:
            continue
        cm = tau_ms * gbar
        if not np.isfinite(cm) or cm <= 0:
            continue
        estimates.append(
            {
                "protocol_id": sweep.protocol.protocol_id,
                "baseline_voltage_mV": baseline_voltage,
                "steady_voltage_mV": steady_voltage,
                "mean_current": mean_current,
                "gbar_leak_soma": gbar,
                "cm_uF_cm2": cm,
                "tau_ms": tau_ms,
            }
        )
    if not estimates:
        return None
    parameters = {
        "gbar_leak_soma": _clip(statistics.median(item["gbar_leak_soma"] for item in estimates), spec_by_name["gbar_leak_soma"]),
        "e_leak_mV": _clip(statistics.median(item["baseline_voltage_mV"] for item in estimates), spec_by_name["e_leak_mV"]),
        "cm_uF_cm2": _clip(statistics.median(item["cm_uF_cm2"] for item in estimates), spec_by_name["cm_uF_cm2"]),
    }
    parameters["v_init_mV"] = parameters["e_leak_mV"]
    return PassiveEstimate(
        parameters=parameters,
        source_protocol_ids=tuple(item["protocol_id"] for item in estimates),
        per_sweep=tuple(estimates),
    )


def _primary_negative_segment(current: np.ndarray, tol: float = 1e-9) -> tuple[int, int] | None:
    negative = np.flatnonzero(current < -tol)
    if negative.size == 0:
        return None
    segments: list[tuple[int, int]] = []
    start = int(negative[0])
    previous = int(negative[0])
    for index in negative[1:]:
        current_index = int(index)
        if current_index != previous + 1:
            segments.append((start, previous + 1))
            start = current_index
        previous = current_index
    segments.append((start, previous + 1))
    return max(
        segments,
        key=lambda item: ((item[1] - item[0]), abs(float(np.mean(current[item[0]:item[1]])))),
    )


def _estimate_tau_ms(segment_voltage: np.ndarray, dt_ms: float, baseline_voltage: float, steady_voltage: float) -> float | None:
    delta_v = steady_voltage - baseline_voltage
    if abs(delta_v) < 1e-6:
        return None
    target = baseline_voltage + (1.0 - np.exp(-1.0)) * delta_v
    if delta_v < 0:
        indices = np.flatnonzero(segment_voltage <= target)
    else:
        indices = np.flatnonzero(segment_voltage >= target)
    if indices.size == 0:
        return None
    return float((int(indices[0]) + 1) * dt_ms)


def _clip(value: float, spec: ParameterSpec) -> float:
    return float(np.clip(value, spec.lower, spec.upper))
