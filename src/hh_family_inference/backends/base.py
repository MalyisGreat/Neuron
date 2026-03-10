from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from ..ir import CellModelIR, StimulusProtocol


@dataclass(frozen=True)
class SimulationResult:
    protocol_id: str
    voltage_mV: np.ndarray
    state_trajectories: Mapping[str, np.ndarray] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


class SimulationBackend(ABC):
    name = "abstract"

    @abstractmethod
    def simulate(self, model_ir: CellModelIR, parameters: Mapping[str, float], protocol: StimulusProtocol) -> SimulationResult:
        raise NotImplementedError
