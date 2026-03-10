from __future__ import annotations

from typing import Mapping

from ..adapters.external import OptionalDependencyUnavailable, optional_import
from ..ir import CellModelIR, StimulusProtocol
from .base import SimulationBackend, SimulationResult


class JaxleyBackend(SimulationBackend):
    name = "jaxley"

    def available(self) -> bool:
        return optional_import("jaxley") is not None

    def translate_ir(self, model_ir: CellModelIR, parameters: Mapping[str, float]) -> dict[str, object]:
        return {
            "model_id": model_ir.model_id,
            "mechanisms": [mechanism.name for mechanism in model_ir.mechanisms],
            "parameters": dict(parameters),
            "note": "Translate these bounded region-level parameters into a Jaxley cell definition when jaxley is installed.",
        }

    def simulate(self, model_ir: CellModelIR, parameters: Mapping[str, float], protocol: StimulusProtocol) -> SimulationResult:
        raise OptionalDependencyUnavailable(
            "Jaxley is not installed in this environment. The adapter exposes translation hooks but not a live runtime here."
        )
