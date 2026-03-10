from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .external import require_dependency
from .nwb import NWBAdapter


class AllenCellTypesAdapter:
    NEURONAL_MODEL_DOWNLOAD_URL = "http://api.brain-map.org/neuronal_model/download/{model_id}"

    def __init__(self, manifest_path: str | Path = "allen_manifest.json") -> None:
        self._manifest_path = str(manifest_path)
        self._nwb = NWBAdapter()

    def neuronal_model_download_url(self, model_id: int) -> str:
        return self.NEURONAL_MODEL_DOWNLOAD_URL.format(model_id=model_id)

    def build_manifest(self, specimen_id: int, model_id: int | None = None) -> dict[str, object]:
        manifest = {
            "specimen_id": specimen_id,
            "manifest_path": self._manifest_path,
            "cell_types_example_docs": "https://allensdk.readthedocs.io/en/latest/_static/examples/nb/cell_types.html",
        }
        if model_id is not None:
            manifest["neuronal_model_id"] = model_id
            manifest["neuronal_model_download_url"] = self.neuronal_model_download_url(model_id)
        return manifest

    def load_dataset(
        self,
        specimen_id: int,
        *,
        cell_id: str | None = None,
        holdout_sweep_numbers: Iterable[int] = (),
    ):
        cell_types_cache_module = require_dependency("allensdk.core.cell_types_cache")
        CellTypesCache = cell_types_cache_module.CellTypesCache
        cache = CellTypesCache(manifest_file=self._manifest_path)
        nwb_path = cache.get_ephys_data(specimen_id)
        sweeps = cache.get_ephys_sweeps(specimen_id)
        dataset = self._nwb.load_dataset(
            nwb_path,
            cell_id=cell_id or f"allen_{specimen_id}",
            holdout_protocol_ids=[str(number) for number in holdout_sweep_numbers],
        )
        return dataset, {"nwb_path": str(nwb_path), "sweeps": sweeps}
