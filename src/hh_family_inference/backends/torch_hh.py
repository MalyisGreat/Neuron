from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
import torch

from ..ir import CellModelIR, StimulusProtocol
from .base import SimulationBackend, SimulationResult


@dataclass(frozen=True)
class ChannelDescriptor:
    state_names: tuple[str, ...]
    current_fn: Callable[[torch.Tensor, Mapping[str, torch.Tensor], Mapping[str, torch.Tensor]], torch.Tensor]
    inf_tau_fn: Callable[[torch.Tensor, Mapping[str, torch.Tensor]], Mapping[str, tuple[torch.Tensor, torch.Tensor]]]


def _sigmoid(voltage: torch.Tensor, midpoint: float, slope: float) -> torch.Tensor:
    return torch.sigmoid((voltage - midpoint) / slope)


def _np_sigmoid(voltage: float, midpoint: float, slope: float) -> float:
    return float(1.0 / (1.0 + np.exp(-(voltage - midpoint) / slope)))


def _ensure_tensor(value: float | torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(dtype=dtype, device=device)
    return torch.tensor(float(value), dtype=dtype, device=device)


def _state_update(
    voltage: torch.Tensor,
    previous: Mapping[str, torch.Tensor],
    descriptor: ChannelDescriptor,
    dt_ms: float,
    parameters: Mapping[str, torch.Tensor],
    channel_name: str,
) -> dict[str, torch.Tensor]:
    inf_tau = descriptor.inf_tau_fn(voltage, parameters)
    tau_scale_name = f"tau_scale_{channel_name}"
    tau_scale = parameters.get(tau_scale_name, voltage.new_tensor(1.0))
    updated: dict[str, torch.Tensor] = {}
    for state_name, (inf, tau) in inf_tau.items():
        tau_adjusted = torch.clamp(tau * tau_scale, min=1e-3)
        decay = torch.exp(-dt_ms / tau_adjusted)
        updated_value = inf + (previous[state_name] - inf) * decay
        updated[state_name] = torch.clamp(updated_value, min=0.0, max=1.0)
    return updated


def _na_fast_inf_tau(voltage: torch.Tensor, parameters: Mapping[str, torch.Tensor]) -> Mapping[str, tuple[torch.Tensor, torch.Tensor]]:
    shift = parameters.get("vshift_na_fast_mV", voltage.new_tensor(0.0))
    v = voltage + shift
    m_inf = _sigmoid(v, -35.0, 7.8)
    tau_m = 0.08 + 0.45 * torch.exp(-((v + 35.0) / 24.0) ** 2)
    h_inf = torch.sigmoid(-(v + 55.0) / 7.0)
    tau_h = 0.4 + 7.0 * torch.sigmoid(-(v + 40.0) / 18.0)
    return {"m": (m_inf, tau_m), "h": (h_inf, tau_h)}


def _kdr_inf_tau(voltage: torch.Tensor, parameters: Mapping[str, torch.Tensor]) -> Mapping[str, tuple[torch.Tensor, torch.Tensor]]:
    shift = parameters.get("vshift_kdr_mV", voltage.new_tensor(0.0))
    v = voltage + shift
    n_inf = _sigmoid(v, -30.0, 10.0)
    tau_n = 0.9 + 4.5 * torch.exp(-((v + 30.0) / 38.0) ** 2)
    return {"n": (n_inf, tau_n)}


def _m_inf_tau(voltage: torch.Tensor, parameters: Mapping[str, torch.Tensor]) -> Mapping[str, tuple[torch.Tensor, torch.Tensor]]:
    shift = parameters.get("vshift_m_mV", voltage.new_tensor(0.0))
    v = voltage + shift
    p_inf = _sigmoid(v, -35.0, 10.0)
    tau_p = 25.0 + 170.0 * torch.sigmoid(-(v + 42.0) / 16.0)
    return {"p": (p_inf, tau_p)}


def _ca_t_inf_tau(voltage: torch.Tensor, parameters: Mapping[str, torch.Tensor]) -> Mapping[str, tuple[torch.Tensor, torch.Tensor]]:
    shift = parameters.get("vshift_ca_t_mV", voltage.new_tensor(0.0))
    v = voltage + shift
    a_inf = _sigmoid(v, -55.0, 6.2)
    tau_a = 1.2 + 4.0 * torch.exp(-((v + 50.0) / 18.0) ** 2)
    b_inf = torch.sigmoid(-(v + 80.0) / 4.0)
    tau_b = 10.0 + 24.0 * torch.sigmoid(-(v + 60.0) / 10.0)
    return {"a": (a_inf, tau_a), "b": (b_inf, tau_b)}


def _ka_inf_tau(voltage: torch.Tensor, parameters: Mapping[str, torch.Tensor]) -> Mapping[str, tuple[torch.Tensor, torch.Tensor]]:
    shift = parameters.get("vshift_ka_mV", voltage.new_tensor(0.0))
    v = voltage + shift
    q_inf = _sigmoid(v, -18.0, 10.0)
    tau_q = 1.5 + 6.0 * torch.exp(-((v + 20.0) / 25.0) ** 2)
    r_inf = torch.sigmoid(-(v + 45.0) / 6.5)
    tau_r = 120.0 + 900.0 * torch.sigmoid(-(v + 50.0) / 8.0)
    return {"q": (q_inf, tau_q), "r": (r_inf, tau_r)}


def _na_fast_current(voltage: torch.Tensor, states: Mapping[str, torch.Tensor], parameters: Mapping[str, torch.Tensor]) -> torch.Tensor:
    gbar = parameters["gbar_na_fast_soma"]
    return gbar * states["m"].pow(3) * states["h"] * (voltage - 50.0)


def _kdr_current(voltage: torch.Tensor, states: Mapping[str, torch.Tensor], parameters: Mapping[str, torch.Tensor]) -> torch.Tensor:
    gbar = parameters["gbar_kdr_soma"]
    return gbar * states["n"].pow(4) * (voltage + 77.0)


def _m_current(voltage: torch.Tensor, states: Mapping[str, torch.Tensor], parameters: Mapping[str, torch.Tensor]) -> torch.Tensor:
    gbar = parameters["gbar_m_soma"]
    return gbar * states["p"] * (voltage + 90.0)


def _ca_t_current(voltage: torch.Tensor, states: Mapping[str, torch.Tensor], parameters: Mapping[str, torch.Tensor]) -> torch.Tensor:
    gbar = parameters["gbar_ca_t_soma"]
    return gbar * states["a"].pow(2) * states["b"] * (voltage - 120.0)


def _ka_current(voltage: torch.Tensor, states: Mapping[str, torch.Tensor], parameters: Mapping[str, torch.Tensor]) -> torch.Tensor:
    gbar = parameters["gbar_ka_soma"]
    return gbar * states["q"].pow(3) * states["r"] * (voltage + 77.0)


CHANNEL_LIBRARY: dict[str, ChannelDescriptor] = {
    "na_fast": ChannelDescriptor(("m", "h"), _na_fast_current, _na_fast_inf_tau),
    "kdr": ChannelDescriptor(("n",), _kdr_current, _kdr_inf_tau),
    "m": ChannelDescriptor(("p",), _m_current, _m_inf_tau),
    "ca_t": ChannelDescriptor(("a", "b"), _ca_t_current, _ca_t_inf_tau),
    "ka": ChannelDescriptor(("q", "r"), _ka_current, _ka_inf_tau),
}


def _np_inf_tau(channel_name: str, voltage: float, parameters: Mapping[str, float]) -> dict[str, tuple[float, float]]:
    if channel_name == "na_fast":
        shift = parameters.get("vshift_na_fast_mV", 0.0)
        v = voltage + shift
        return {
            "m": (_np_sigmoid(v, -35.0, 7.8), float(0.08 + 0.45 * np.exp(-((v + 35.0) / 24.0) ** 2))),
            "h": (float(1.0 / (1.0 + np.exp((v + 55.0) / 7.0))), float(0.4 + 7.0 / (1.0 + np.exp((v + 40.0) / 18.0)))),
        }
    if channel_name == "kdr":
        shift = parameters.get("vshift_kdr_mV", 0.0)
        v = voltage + shift
        return {"n": (_np_sigmoid(v, -30.0, 10.0), float(0.9 + 4.5 * np.exp(-((v + 30.0) / 38.0) ** 2)))}
    if channel_name == "m":
        shift = parameters.get("vshift_m_mV", 0.0)
        v = voltage + shift
        return {"p": (_np_sigmoid(v, -35.0, 10.0), float(25.0 + 170.0 / (1.0 + np.exp((v + 42.0) / 16.0))))}
    if channel_name == "ca_t":
        shift = parameters.get("vshift_ca_t_mV", 0.0)
        v = voltage + shift
        return {
            "a": (_np_sigmoid(v, -55.0, 6.2), float(1.2 + 4.0 * np.exp(-((v + 50.0) / 18.0) ** 2))),
            "b": (float(1.0 / (1.0 + np.exp((v + 80.0) / 4.0))), float(10.0 + 24.0 / (1.0 + np.exp((v + 60.0) / 10.0)))),
        }
    if channel_name == "ka":
        shift = parameters.get("vshift_ka_mV", 0.0)
        v = voltage + shift
        return {
            "q": (_np_sigmoid(v, -18.0, 10.0), float(1.5 + 6.0 * np.exp(-((v + 20.0) / 25.0) ** 2))),
            "r": (float(1.0 / (1.0 + np.exp((v + 45.0) / 6.5))), float(120.0 + 900.0 / (1.0 + np.exp((v + 50.0) / 8.0)))),
        }
    raise KeyError(channel_name)


def _np_current(channel_name: str, voltage: float, states: Mapping[str, float], parameters: Mapping[str, float]) -> float:
    if channel_name == "na_fast":
        return float(parameters["gbar_na_fast_soma"] * states["m"] ** 3 * states["h"] * (voltage - 50.0))
    if channel_name == "kdr":
        return float(parameters["gbar_kdr_soma"] * states["n"] ** 4 * (voltage + 77.0))
    if channel_name == "m":
        return float(parameters["gbar_m_soma"] * states["p"] * (voltage + 90.0))
    if channel_name == "ca_t":
        return float(parameters["gbar_ca_t_soma"] * states["a"] ** 2 * states["b"] * (voltage - 120.0))
    if channel_name == "ka":
        return float(parameters["gbar_ka_soma"] * states["q"] ** 3 * states["r"] * (voltage + 77.0))
    raise KeyError(channel_name)


def _ionic_current_torch(
    voltage: torch.Tensor,
    active_channels: list[str],
    states: Mapping[str, Mapping[str, torch.Tensor]],
    leak_conductance: torch.Tensor,
    leak_reversal: torch.Tensor,
    parameters: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    ionic = leak_conductance * (voltage - leak_reversal)
    for channel_name in active_channels:
        ionic = ionic + CHANNEL_LIBRARY[channel_name].current_fn(voltage, states[channel_name], parameters)
    return ionic


def _ionic_current_numpy(
    voltage: float,
    active_channels: list[str],
    states: Mapping[str, Mapping[str, float]],
    leak_conductance: float,
    leak_reversal: float,
    parameters: Mapping[str, float],
) -> float:
    ionic = leak_conductance * (voltage - leak_reversal)
    for channel_name in active_channels:
        ionic += _np_current(channel_name, voltage, states[channel_name], parameters)
    return float(ionic)


class TorchHHBackend(SimulationBackend):
    name = "torch_hh"

    def __init__(self, dtype: torch.dtype = torch.float32) -> None:
        self._dtype = dtype
        self._device = torch.device("cpu")

    def simulate_torch(
        self,
        model_ir: CellModelIR,
        parameters: Mapping[str, float | torch.Tensor],
        protocol: StimulusProtocol,
        record_states: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        current = torch.as_tensor(protocol.current, dtype=self._dtype, device=self._device)
        typed_parameters = {name: _ensure_tensor(value, self._dtype, self._device) for name, value in parameters.items()}
        leak_conductance = typed_parameters["gbar_leak_soma"]
        leak_reversal = typed_parameters["e_leak_mV"]
        capacitance = typed_parameters["cm_uF_cm2"]
        voltage = torch.empty_like(current)
        voltage[0] = typed_parameters.get("v_init_mV", leak_reversal)

        active_channels = [mechanism.name for mechanism in model_ir.mechanisms if mechanism.name != "leak"]
        states: dict[str, dict[str, torch.Tensor]] = {}
        for channel_name in active_channels:
            descriptor = CHANNEL_LIBRARY[channel_name]
            initial = descriptor.inf_tau_fn(voltage[0], typed_parameters)
            states[channel_name] = {state_name: inf_tau[0] for state_name, inf_tau in initial.items()}

        recorded_states: dict[str, list[torch.Tensor]] = {}
        if record_states:
            for channel_name, channel_states in states.items():
                for state_name, value in channel_states.items():
                    recorded_states[f"{channel_name}.{state_name}"] = [value]

        for index in range(1, current.shape[0]):
            v_prev = voltage[index - 1]
            predictor_states = {
                channel_name: _state_update(v_prev, states[channel_name], CHANNEL_LIBRARY[channel_name], protocol.dt_ms, typed_parameters, channel_name)
                for channel_name in active_channels
            }
            ionic_prev = _ionic_current_torch(v_prev, active_channels, states, leak_conductance, leak_reversal, typed_parameters)
            dv_prev = (current[index - 1] - ionic_prev) / capacitance
            v_predict = v_prev + protocol.dt_ms * dv_prev
            midpoint_voltage = 0.5 * (v_prev + v_predict)
            next_states = {
                channel_name: _state_update(
                    midpoint_voltage,
                    states[channel_name],
                    CHANNEL_LIBRARY[channel_name],
                    protocol.dt_ms,
                    typed_parameters,
                    channel_name,
                )
                for channel_name in active_channels
            }
            ionic_next = _ionic_current_torch(v_predict, active_channels, next_states, leak_conductance, leak_reversal, typed_parameters)
            dv_next = (current[index] - ionic_next) / capacitance
            v_next = v_prev + 0.5 * protocol.dt_ms * (dv_prev + dv_next)
            voltage[index] = torch.clamp(v_next, min=-120.0, max=80.0)
            states = next_states
            if record_states:
                for channel_name, channel_states in states.items():
                    for state_name, value in channel_states.items():
                        recorded_states[f"{channel_name}.{state_name}"].append(value)

        state_trajectories = {}
        if record_states:
            for name, values in recorded_states.items():
                state_trajectories[name] = torch.stack(values)
        return voltage, state_trajectories

    def simulate(self, model_ir: CellModelIR, parameters: Mapping[str, float], protocol: StimulusProtocol) -> SimulationResult:
        current = np.asarray(protocol.current, dtype=np.float64)
        voltage = np.empty_like(current)
        leak_conductance = float(parameters["gbar_leak_soma"])
        leak_reversal = float(parameters["e_leak_mV"])
        capacitance = float(parameters["cm_uF_cm2"])
        voltage[0] = float(parameters.get("v_init_mV", leak_reversal))
        active_channels = [mechanism.name for mechanism in model_ir.mechanisms if mechanism.name != "leak"]
        states: dict[str, dict[str, float]] = {}
        for channel_name in active_channels:
            initial = _np_inf_tau(channel_name, float(voltage[0]), parameters)
            states[channel_name] = {state_name: inf_tau[0] for state_name, inf_tau in initial.items()}
        for index in range(1, current.shape[0]):
            v_prev = float(voltage[index - 1])
            ionic_prev = _ionic_current_numpy(v_prev, active_channels, states, leak_conductance, leak_reversal, parameters)
            dv_prev = (current[index - 1] - ionic_prev) / capacitance
            v_predict = float(v_prev + protocol.dt_ms * dv_prev)
            midpoint_voltage = 0.5 * (v_prev + v_predict)
            next_states: dict[str, dict[str, float]] = {}
            for channel_name in active_channels:
                tau_scale = float(parameters.get(f"tau_scale_{channel_name}", 1.0))
                inf_tau = _np_inf_tau(channel_name, midpoint_voltage, parameters)
                next_states[channel_name] = {}
                for state_name, (inf, tau) in inf_tau.items():
                    tau_adjusted = max(1e-3, tau * tau_scale)
                    decay = float(np.exp(-protocol.dt_ms / tau_adjusted))
                    updated = inf + (states[channel_name][state_name] - inf) * decay
                    next_states[channel_name][state_name] = float(np.clip(updated, 0.0, 1.0))
            ionic_next = _ionic_current_numpy(v_predict, active_channels, next_states, leak_conductance, leak_reversal, parameters)
            dv_next = (current[index] - ionic_next) / capacitance
            voltage[index] = float(np.clip(v_prev + 0.5 * protocol.dt_ms * (dv_prev + dv_next), -120.0, 80.0))
            states = next_states
        return SimulationResult(
            protocol_id=protocol.protocol_id,
            voltage_mV=voltage,
            state_trajectories={},
            metadata={"backend": self.name},
        )
