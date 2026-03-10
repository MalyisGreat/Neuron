from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ir import DatasetBundle, StimulusProtocol, SweepRecording
from .library import MotifTemplate, build_curated_library


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    description: str
    dataset: DatasetBundle
    ground_truth_motif_id: str
    ground_truth_parameters: dict[str, float]


def make_step_protocol(
    protocol_id: str,
    amplitude: float,
    delay_ms: float = 40.0,
    duration_ms: float = 160.0,
    total_duration_ms: float = 260.0,
    dt_ms: float = 0.1,
    holdout: bool = False,
    tags: tuple[str, ...] = (),
) -> StimulusProtocol:
    total_steps = int(round(total_duration_ms / dt_ms))
    current = np.zeros(total_steps, dtype=np.float64)
    start = int(round(delay_ms / dt_ms))
    stop = min(total_steps, int(round((delay_ms + duration_ms) / dt_ms)))
    current[start:stop] = amplitude
    return StimulusProtocol(protocol_id=protocol_id, current=current, dt_ms=dt_ms, holdout=holdout, tags=tags)


def make_ramp_protocol(
    protocol_id: str,
    start_amplitude: float,
    stop_amplitude: float,
    delay_ms: float = 40.0,
    duration_ms: float = 180.0,
    total_duration_ms: float = 280.0,
    dt_ms: float = 0.1,
    holdout: bool = False,
    tags: tuple[str, ...] = (),
) -> StimulusProtocol:
    total_steps = int(round(total_duration_ms / dt_ms))
    current = np.zeros(total_steps, dtype=np.float64)
    start = int(round(delay_ms / dt_ms))
    stop = min(total_steps, int(round((delay_ms + duration_ms) / dt_ms)))
    current[start:stop] = np.linspace(start_amplitude, stop_amplitude, stop - start, dtype=np.float64)
    return StimulusProtocol(protocol_id=protocol_id, current=current, dt_ms=dt_ms, holdout=holdout, tags=tags)


def make_noise_protocol(
    protocol_id: str,
    scale: float,
    seed: int,
    delay_ms: float = 30.0,
    duration_ms: float = 190.0,
    total_duration_ms: float = 270.0,
    dt_ms: float = 0.1,
    holdout: bool = False,
    tags: tuple[str, ...] = (),
) -> StimulusProtocol:
    total_steps = int(round(total_duration_ms / dt_ms))
    current = np.zeros(total_steps, dtype=np.float64)
    start = int(round(delay_ms / dt_ms))
    stop = min(total_steps, int(round((delay_ms + duration_ms) / dt_ms)))
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, scale, stop - start)
    kernel = np.ones(35, dtype=np.float64) / 35.0
    smoothed = np.convolve(raw, kernel, mode="same")
    current[start:stop] = smoothed
    return StimulusProtocol(protocol_id=protocol_id, current=current, dt_ms=dt_ms, holdout=holdout, tags=tags)


class BenchmarkFactory:
    def __init__(self) -> None:
        self._motifs = {motif.motif_id: motif for motif in build_curated_library()}

    def names(self) -> tuple[str, ...]:
        return ("tonic_spiker", "adapting_spiker", "rebound_burster")

    def build(self, name: str, simulator) -> BenchmarkCase:
        builders = {
            "tonic_spiker": self._build_tonic_spiker,
            "adapting_spiker": self._build_adapting_spiker,
            "rebound_burster": self._build_rebound_burster,
        }
        if name not in builders:
            raise ValueError(f"Unknown benchmark: {name}")
        return builders[name](simulator)

    def _materialize_case(
        self,
        case_name: str,
        description: str,
        motif: MotifTemplate,
        parameters: dict[str, float],
        protocols: tuple[StimulusProtocol, ...],
        simulator,
    ) -> BenchmarkCase:
        model_ir = motif.build_ir(protocols)
        sweeps = []
        for protocol in protocols:
            voltage = simulator.simulate(model_ir, parameters, protocol).voltage_mV
            sweeps.append(SweepRecording(protocol=protocol, voltage_mV=voltage))
        return BenchmarkCase(
            name=case_name,
            description=description,
            dataset=DatasetBundle(cell_id=f"{case_name}_synthetic", sweeps=tuple(sweeps), source="synthetic"),
            ground_truth_motif_id=motif.motif_id,
            ground_truth_parameters=parameters,
        )

    def _build_tonic_spiker(self, simulator) -> BenchmarkCase:
        motif = self._motifs["classic_spiker"]
        protocols = (
            make_step_protocol("hyperpolarizing_train", amplitude=-2.5, holdout=False, tags=("hyperpolarizing",)),
            make_step_protocol("depolarizing_train", amplitude=6.0, holdout=False, tags=("depolarizing",)),
            make_ramp_protocol("ramp_holdout", start_amplitude=0.0, stop_amplitude=7.0, holdout=True, tags=("ramp",)),
        )
        parameters = {
            "gbar_na_fast_soma": 120.0,
            "gbar_kdr_soma": 36.0,
            "gbar_leak_soma": 0.3,
            "e_leak_mV": -54.387,
            "cm_uF_cm2": 1.0,
        }
        return self._materialize_case("tonic_spiker", "Synthetic Na/K/leak spiker.", motif, parameters, protocols, simulator)

    def _build_adapting_spiker(self, simulator) -> BenchmarkCase:
        motif = self._motifs["adapting_spiker"]
        protocols = (
            make_step_protocol("hyperpolarizing_train", amplitude=-2.5, holdout=False, tags=("hyperpolarizing",)),
            make_step_protocol("depolarizing_train", amplitude=6.5, holdout=False, tags=("depolarizing",)),
            make_step_protocol("depolarizing_holdout", amplitude=8.0, holdout=True, tags=("depolarizing",)),
            make_noise_protocol("noise_holdout", scale=2.0, seed=19, holdout=True, tags=("noise",)),
        )
        parameters = {
            "gbar_na_fast_soma": 120.0,
            "gbar_kdr_soma": 36.0,
            "gbar_leak_soma": 0.3,
            "e_leak_mV": -54.387,
            "cm_uF_cm2": 1.0,
            "gbar_m_soma": 0.08,
            "tau_scale_m": 1.0,
        }
        return self._materialize_case("adapting_spiker", "Synthetic adapting spiker with an M-current.", motif, parameters, protocols, simulator)

    def _build_rebound_burster(self, simulator) -> BenchmarkCase:
        motif = self._motifs["rebound_burster"]
        protocols = (
            make_step_protocol("hyperpolarizing_train", amplitude=-4.5, duration_ms=260.0, holdout=False, tags=("hyperpolarizing",)),
            make_step_protocol("depolarizing_train", amplitude=4.5, holdout=False, tags=("depolarizing",)),
            make_ramp_protocol("ramp_holdout", start_amplitude=-1.0, stop_amplitude=5.0, holdout=True, tags=("ramp",)),
        )
        parameters = {
            "gbar_na_fast_soma": 120.0,
            "gbar_kdr_soma": 36.0,
            "gbar_leak_soma": 0.3,
            "e_leak_mV": -54.387,
            "cm_uF_cm2": 1.0,
            "gbar_m_soma": 0.08,
            "tau_scale_m": 1.0,
            "gbar_ca_t_soma": 0.9,
            "tau_scale_ca_t": 1.0,
            "vshift_ca_t_mV": 0.0,
        }
        return self._materialize_case("rebound_burster", "Synthetic rebound burster with low-threshold calcium.", motif, parameters, protocols, simulator)
