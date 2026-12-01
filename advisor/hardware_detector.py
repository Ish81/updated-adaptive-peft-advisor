
import os
import platform
import shutil
import subprocess
import math

GIB = 1024 ** 3


def detect_hardware():

    profile = {
        "source": "automatic",
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "physical_cpus": None,
        "total_ram_gib": None,
        "available_ram_gib": None,
        "available_disk_gib": None,
        "cuda_available": False,
        "gpu_count": 0,
        "gpus": [],
        "warnings": []
    }

    try:
        import psutil

        memory = psutil.virtual_memory()

        profile["physical_cpus"] = psutil.cpu_count(
            logical=False
        )

        profile["total_ram_gib"] = round(
            memory.total / GIB, 4
        )

        profile["available_ram_gib"] = round(
            memory.available / GIB, 4
        )

    except ImportError:

        profile["warnings"].append(
            "psutil unavailable; RAM detection skipped."
        )

    profile["available_disk_gib"] = round(
        shutil.disk_usage(os.getcwd()).free / GIB,
        4
    )

    try:
        import torch

        profile["cuda_available"] = (
            torch.cuda.is_available()
        )

        if profile["cuda_available"]:

            profile["gpu_count"] = (
                torch.cuda.device_count()
            )

            for index in range(profile["gpu_count"]):

                properties = (
                    torch.cuda.get_device_properties(index)
                )

                free, total = torch.cuda.mem_get_info(
                    index
                )

                profile["gpus"].append({
                    "index": index,
                    "name": properties.name,
                    "total_vram_gib": round(total / GIB, 4),
                    "available_vram_gib": round(free / GIB, 4),
                    "compute_capability": (
                        f"{properties.major}.{properties.minor}"
                    ),
                    "backend": "pytorch_cuda"
                })

    except Exception as error:

        profile["warnings"].append(
            f"CUDA detection unavailable: {error}"
        )

    if not profile["gpus"] and shutil.which("nvidia-smi"):

        try:

            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total,memory.free",
                    "--format=csv,noheader,nounits"
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=10
            )

            for line in result.stdout.strip().splitlines():

                index, name, total, free = [
                    value.strip()
                    for value in line.split(",")
                ]

                profile["gpus"].append({
                    "index": int(index),
                    "name": name,
                    "total_vram_gib": round(
                        float(total) / 1024, 4
                    ),
                    "available_vram_gib": round(
                        float(free) / 1024, 4
                    ),
                    "backend": "nvidia_smi"
                })

            profile["gpu_count"] = len(profile["gpus"])

        except Exception as error:

            profile["warnings"].append(
                f"NVIDIA detection failed: {error}"
            )

    profile["execution_target"] = (
        "gpu" if profile["gpus"] else "cpu"
    )

    return profile


def manual_hardware_profile(
    gpu_name,
    available_vram_gib,
    total_vram_gib=None,
    available_ram_gib=None,
    logical_cpus=None
):

    available_vram_gib = float(available_vram_gib)

    if total_vram_gib is None:
        total_vram_gib = available_vram_gib

    total_vram_gib = float(total_vram_gib)

    if not all(
        math.isfinite(v)
        for v in [available_vram_gib, total_vram_gib]
    ):
        raise ValueError("VRAM values must be finite.")

    if available_vram_gib < 0:
        raise ValueError("Available VRAM cannot be negative.")

    if total_vram_gib < available_vram_gib:
        raise ValueError(
            "Available VRAM cannot exceed total VRAM."
        )

    if available_ram_gib is not None:
        available_ram_gib = float(available_ram_gib)

        if (
            not math.isfinite(available_ram_gib)
            or available_ram_gib < 0
        ):
            raise ValueError("Invalid RAM value.")

    if logical_cpus is not None:
        if int(logical_cpus) != logical_cpus or logical_cpus < 1:
            raise ValueError("Invalid CPU count.")

    return {
        "source": "manual",
        "execution_target": (
            "gpu" if total_vram_gib > 0 else "cpu"
        ),
        "gpu_name": gpu_name,
        "total_vram_gib": total_vram_gib,
        "available_vram_gib": available_vram_gib,
        "available_ram_gib": available_ram_gib,
        "logical_cpus": logical_cpus,
        "hardware_verified": False,
        "benchmark_gpu": "NVIDIA Tesla T4"
    }
