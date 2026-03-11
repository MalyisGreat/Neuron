from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..ir import DatasetBundle, StimulusProtocol, SweepRecording


class JsonDatasetAdapter:
    def load_dataset(self, path: str | Path) -> DatasetBundle:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        sweeps = []
        for item in payload.get("sweeps", []):
            protocol = StimulusProtocol(
                protocol_id=item["protocol_id"],
                current=np.asarray(item["current"], dtype=np.float64),
                dt_ms=float(item["dt_ms"]),
                current_units=item.get("current_units", "uA_per_cm2"),
                holdout=bool(item.get("holdout", False)),
                tags=tuple(item.get("tags", [])),
                metadata=item.get("protocol_metadata", {}),
            )
            voltage = np.asarray(item["voltage_mV"], dtype=np.float64)
            if protocol.current.shape != voltage.shape:
                raise ValueError(
                    f"Sweep '{protocol.protocol_id}' has mismatched current ({protocol.current.shape}) and voltage ({voltage.shape}) lengths."
                )
            sweeps.append(
                SweepRecording(
                    protocol=protocol,
                    voltage_mV=voltage,
                    recording_site=item.get("recording_site", "soma"),
                    metadata=item.get("recording_metadata", {}),
                    sweep_id=item.get("sweep_id"),
                )
            )
        return DatasetBundle(
            cell_id=payload.get("cell_id", Path(path).stem),
            sweeps=tuple(sweeps),
            source=payload.get("source", "json"),
            metadata=payload.get("metadata", {}),
        )

    def dump_dataset(self, dataset: DatasetBundle, path: str | Path) -> None:
        payload = asdict(dataset)
        for sweep in payload["sweeps"]:
            sweep["voltage_mV"] = list(sweep["voltage_mV"])
            sweep["protocol"]["current"] = list(sweep["protocol"]["current"])
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def example_payload(self) -> dict[str, Any]:
        return {
            "cell_id": "example_cell",
            "source": "json",
            "metadata": {"description": "Current-clamp dataset schema for hh_family_inference."},
            "sweeps": [
                {
                    "protocol_id": "depolarizing_train",
                    "sweep_id": "depolarizing_train__rep1",
                    "dt_ms": 0.1,
                    "current_units": "uA_per_cm2",
                    "current": [0.0, 0.0, 4.0, 4.0, 0.0],
                    "voltage_mV": [-65.0, -65.0, -55.0, -40.0, -60.0],
                    "holdout": False,
                    "tags": ["depolarizing"],
                    "recording_site": "soma",
                }
            ],
        }
