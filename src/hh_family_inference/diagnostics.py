from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import platform
import shutil
import sys
from typing import Any

import torch

from .adapters import dependency_status


@lru_cache(maxsize=4)
def collect_runtime_environment(root: str | Path | None = None) -> dict[str, Any]:
    cwd = Path(root or Path.cwd()).resolve()
    disk = shutil.disk_usage(cwd)
    cuda_devices: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            cuda_devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_gib": round(properties.total_memory / (1024**3), 2),
                }
            )
    return {
        "cwd": str(cwd),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cuda_devices": cuda_devices,
        "disk_free_gib": round(disk.free / (1024**3), 2),
        "disk_total_gib": round(disk.total / (1024**3), 2),
    }


def build_doctor_report(root: str | Path | None = None) -> dict[str, Any]:
    environment = collect_runtime_environment(root)
    dependencies = [
        {
            "name": status.name,
            "available": status.available,
            "note": status.note,
        }
        for status in dependency_status()
    ]
    missing = [item["name"] for item in dependencies if not item["available"]]
    recommendations = []
    if "pynwb" in missing:
        recommendations.append("Install `pynwb` to run the NWB-first ingestion path against Allen or lab datasets.")
    if "allensdk" in missing:
        recommendations.append("Install `allensdk` to fetch Allen Cell Types ephys data and manifests directly.")
    if "neuron" in missing:
        recommendations.append("Install `neuron` to compile and execute imported NMODL mechanisms and legacy bundles.")
    if "sbi" in missing:
        recommendations.append("Install `sbi` when you are ready to replace the empirical ensemble with calibrated posterior inference.")
    if not recommendations:
        recommendations.append("Optional dependency surface is available; the next step is exercising real NWB, Allen, and NEURON imports.")
    return {
        "runtime_environment": environment,
        "optional_dependencies": dependencies,
        "recommended_next_steps": recommendations,
    }
