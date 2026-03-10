from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import subprocess
from typing import Mapping

import numpy as np

from ..ir import CellModelIR, StimulusProtocol
from ..adapters.external import OptionalDependencyUnavailable, optional_import
from .base import SimulationBackend, SimulationResult


@dataclass(frozen=True)
class NeuronImportPlan:
    root: str
    hoc_files: tuple[str, ...]
    mod_files: tuple[str, ...]
    python_files: tuple[str, ...]
    likely_entrypoints: tuple[str, ...]
    mod_directories: tuple[str, ...]
    compile_required: bool
    compile_command: tuple[str, ...]
    run_command_hint: tuple[str, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class NeuronReferenceComparison:
    protocol_id: str
    rmse_mV: float
    mean_abs_error_mV: float
    max_abs_error_mV: float
    note: str = ""


def inspect_neuron_bundle(path: str | Path) -> NeuronImportPlan:
    root = Path(path)
    hoc_files = sorted(str(item) for item in root.rglob("*.hoc"))
    mod_files = sorted(str(item) for item in root.rglob("*.mod"))
    python_files = sorted(str(item) for item in root.rglob("*.py"))
    mod_directories = tuple(sorted({str(Path(file_path).parent) for file_path in mod_files}))
    likely_entrypoints = tuple(
        file_path
        for file_path in hoc_files + python_files
        if Path(file_path).stem.lower() in {"init", "main", "mosinit", "run"}
    )
    compile_command = ("mknrndll",) if subprocess.os.name == "nt" else ("nrnivmodl",)
    run_command_hint = ()
    if likely_entrypoints:
        first_entry = likely_entrypoints[0]
        suffix = Path(first_entry).suffix.lower()
        if suffix == ".hoc":
            run_command_hint = ("nrniv", first_entry)
        elif suffix == ".py":
            run_command_hint = ("python", first_entry)
    notes = [
        "Compile NMODL mechanisms before execution when `.mod` files are present." if mod_files else "No `.mod` files were found.",
        "Legacy imports are expected to execute in NEURON first rather than being auto-converted into another simulator.",
    ]
    return NeuronImportPlan(
        root=str(root),
        hoc_files=tuple(hoc_files),
        mod_files=tuple(mod_files),
        python_files=tuple(python_files),
        likely_entrypoints=likely_entrypoints,
        mod_directories=mod_directories,
        compile_required=bool(mod_files),
        compile_command=compile_command,
        run_command_hint=run_command_hint,
        notes=tuple(notes),
    )


class NeuronBackend(SimulationBackend):
    name = "neuron"

    def available(self) -> bool:
        return optional_import("neuron") is not None

    def compile_mechanisms(self, bundle_root: str | Path) -> subprocess.CompletedProcess[str]:
        if not self.available():
            raise OptionalDependencyUnavailable("NEURON is not installed, so NMODL mechanisms cannot be compiled.")
        bundle_root = Path(bundle_root)
        command = ["mknrndll"] if subprocess.os.name == "nt" else ["nrnivmodl"]
        return subprocess.run(command, cwd=bundle_root, check=True, text=True, capture_output=True)

    def translate_ir(self, model_ir: CellModelIR, parameters: Mapping[str, float]) -> dict[str, object]:
        return {
            "model_id": model_ir.model_id,
            "section_groups": list(model_ir.section_groups),
            "mechanisms": [mechanism.name for mechanism in model_ir.mechanisms],
            "parameters": dict(parameters),
            "note": "This translation manifest is the stable bridge to a Python-side NEURON executor.",
        }

    def simulate(self, model_ir: CellModelIR, parameters: Mapping[str, float], protocol: StimulusProtocol) -> SimulationResult:
        if self.available() and self.supports_builtin_hh(model_ir):
            return self._simulate_builtin_hh(model_ir, parameters, protocol)
        raise OptionalDependencyUnavailable(
            "The generic legacy NEURON execution path is an adapter boundary in this MVP. "
            "Use TorchHHBackend today or install NEURON and connect a concrete bundle runner."
        )

    def supports_builtin_hh(self, model_ir: CellModelIR) -> bool:
        mechanism_names = {mechanism.name for mechanism in model_ir.mechanisms}
        return (
            model_ir.morphology.kind == "single_compartment"
            and mechanism_names.issubset({"na_fast", "kdr", "leak"})
            and {"na_fast", "kdr", "leak"}.issubset(mechanism_names)
        )

    def compare_to_backend(
        self,
        *,
        other_backend,
        model_ir: CellModelIR,
        parameters: Mapping[str, float],
        protocol: StimulusProtocol,
    ) -> NeuronReferenceComparison:
        neuron_result = self.simulate(model_ir, parameters, protocol)
        other_result = other_backend.simulate(model_ir, parameters, protocol)
        error = np.asarray(neuron_result.voltage_mV) - np.asarray(other_result.voltage_mV)
        return NeuronReferenceComparison(
            protocol_id=protocol.protocol_id,
            rmse_mV=float(np.sqrt(np.mean(np.square(error)))),
            mean_abs_error_mV=float(np.mean(np.abs(error))),
            max_abs_error_mV=float(np.max(np.abs(error))),
            note="Built-in NEURON hh is only a partial reference for the reduced backend; kinetics are not identical outside the classic motif.",
        )

    def _simulate_builtin_hh(
        self,
        model_ir: CellModelIR,
        parameters: Mapping[str, float],
        protocol: StimulusProtocol,
    ) -> SimulationResult:
        neuron_module = optional_import("neuron")
        if neuron_module is None:
            raise OptionalDependencyUnavailable("NEURON is not installed in this environment.")
        h = neuron_module.h
        h.load_file("stdrun.hoc")
        h.dt = float(protocol.dt_ms)
        h.steps_per_ms = 1.0 / max(1e-6, float(protocol.dt_ms))
        soma = h.Section(name="soma")
        dims = dict(model_ir.morphology.section_groups.get("soma", {}))
        soma.L = float(dims.get("length_um", 25.0))
        soma.diam = float(dims.get("diameter_um", 25.0))
        soma.cm = float(parameters["cm_uF_cm2"])
        soma.insert("hh")
        soma.gnabar_hh = float(parameters["gbar_na_fast_soma"])
        soma.gkbar_hh = float(parameters["gbar_kdr_soma"])
        soma.gl_hh = float(parameters["gbar_leak_soma"])
        soma.el_hh = float(parameters["e_leak_mV"])

        iclamp = h.IClamp(soma(0.5))
        iclamp.delay = 0.0
        iclamp.dur = max(float(protocol.duration_ms), float(protocol.dt_ms))
        current_nA = self._protocol_current_to_nA(protocol, soma_area_cm2=self._soma_area_cm2(soma))
        current_vec = h.Vector(current_nA.tolist())
        time_vec = h.Vector((np.arange(current_nA.shape[0], dtype=np.float64) * float(protocol.dt_ms)).tolist())
        current_vec.play(iclamp._ref_amp, time_vec, 1)

        voltage_vec = h.Vector()
        voltage_vec.record(soma(0.5)._ref_v)

        h.finitialize(float(parameters.get("v_init_mV", parameters["e_leak_mV"])))
        h.tstop = max(0.0, float((protocol.current.shape[0] - 1) * protocol.dt_ms))
        h.run()
        voltage = np.asarray(voltage_vec, dtype=np.float64)
        if voltage.shape[0] > protocol.current.shape[0]:
            voltage = voltage[: protocol.current.shape[0]]
        elif voltage.shape[0] < protocol.current.shape[0]:
            voltage = np.pad(voltage, (0, protocol.current.shape[0] - voltage.shape[0]), mode="edge")
        return SimulationResult(
            protocol_id=protocol.protocol_id,
            voltage_mV=voltage,
            state_trajectories={},
            metadata={"backend": self.name, "execution_mode": "builtin_hh"},
        )

    def _soma_area_cm2(self, soma) -> float:
        area_um2 = math.pi * float(soma.diam) * float(soma.L)
        return area_um2 * 1e-8

    def _protocol_current_to_nA(self, protocol: StimulusProtocol, *, soma_area_cm2: float) -> np.ndarray:
        current = np.asarray(protocol.current, dtype=np.float64)
        units = str(protocol.current_units).lower()
        if units in {"ua_per_cm2", "uA_per_cm2".lower()}:
            return current * soma_area_cm2 * 1000.0
        if units == "na":
            return current
        if units == "pa":
            return current * 1e-3
        return current
