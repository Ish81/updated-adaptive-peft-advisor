
from pathlib import Path
import pandas as pd
import json


class PerformancePredictor:

    def __init__(self, project_dir=None):

        self.project_dir = Path(
            project_dir or Path(__file__).resolve().parents[1]
        )

        self.catalogue = pd.read_csv(
            self.project_dir
            / "data/gpu_hardware_catalogue.csv"
        )

        self.settings = json.loads(
            (
                self.project_dir
                / "configs/performance_prediction.json"
            ).read_text()
        )

    def get_gpu(self, gpu_name):

        aliases = {
            "nvidia tesla t4": "Tesla T4",
            "nvidia t4": "Tesla T4",
            "t4": "Tesla T4",
            "l4": "NVIDIA L4",
            "l40s": "NVIDIA L40S",
            "nvidia a100-sxm4-40gb": "A100 40 GB",
            "nvidia a100-sxm4-80gb": "A100 80 GB",
            "nvidia h100 80gb hbm3": "H100 80 GB",
            "nvidia geforce rtx 3060": "RTX 3060 12GB",
            "nvidia geforce rtx 3090": "RTX 3090",
            "nvidia geforce rtx 4060": "RTX 4060",
            "nvidia geforce rtx 4090": "RTX 4090"
        }

        gpu_name = aliases.get(
            str(gpu_name).strip().casefold(),
            str(gpu_name).strip()
        )

        matches = self.catalogue[
            self.catalogue["gpu_name"]
            .str.casefold()
            .eq(str(gpu_name).casefold())
        ]

        if matches.empty:
            return None

        return matches.iloc[0].to_dict()

    def predict(self, gpu_name, reference_time, mode):

        if mode not in ["training", "deployment"]:
            raise ValueError("Invalid prediction mode.")

        reference = self.get_gpu(
            self.settings["reference_gpu"]
        )

        target = self.get_gpu(gpu_name)

        if target is None:

            return {
                "gpu_name": gpu_name,
                "reference_time": float(reference_time),
                "predicted_time": None,
                "estimated_speedup": None,
                "status": "unknown_hardware",
                "calibrated": False
            }

        compute_ratio = (
            target["fp16_tensor_tflops"]
            / reference["fp16_tensor_tflops"]
        )

        bandwidth_ratio = (
            target["memory_bandwidth_gbps"]
            / reference["memory_bandwidth_gbps"]
        )

        weights = self.settings[mode]

        relative_time = (
            weights["compute_fraction"] / compute_ratio
            + weights["memory_fraction"] / bandwidth_ratio
            + weights["fixed_overhead_fraction"]
        )

        predicted_time = (
            float(reference_time) * relative_time
        )

        is_reference = (
            target["gpu_name"] == reference["gpu_name"]
        )

        return {
            "gpu_name": gpu_name,
            "reference_time": float(reference_time),
            "predicted_time": predicted_time,
            "estimated_speedup": 1 / relative_time,
            "compute_ratio": compute_ratio,
            "bandwidth_ratio": bandwidth_ratio,
            "status": (
                "measured_reference"
                if is_reference
                else "analytical_estimate"
            ),
            "calibrated": is_reference
        }
