
import json
from pathlib import Path

from .knowledge_base_loader import KnowledgeBase
from .hardware_detector import detect_hardware
from .constraint_filter import filter_candidates
from .scoring import score_candidates
from .hardware_adaptation import adapt_candidates


class AdvisorEngine:

    def __init__(self, project_dir=None):

        self.kb = KnowledgeBase(project_dir)
        self.project_dir = Path(
            project_dir or Path(__file__).resolve().parents[1]
        )

        with open(
            self.kb.config_dir / "scoring_policies.json"
        ) as f:
            self.scoring_policies = json.load(f)

    @staticmethod
    def records(dataframe):

        return json.loads(
            dataframe.to_json(orient="records")
        )

    def recommend(
        self,
        hardware_profile=None,
        mode="training",
        priority="balanced",
        minimum_f1=0.0,
        max_training_minutes=None,
        max_latency_ms=None,
        allowed_models=None,
        allowed_methods=None,
        allowed_precisions=None,
        policy="unified",
        top_k=3,
        gpu_index=0,
        custom_weights=None
    ):

        if mode not in ["training", "deployment"]:
            raise ValueError("Invalid mode.")

        if policy not in ["unified", "legacy"]:
            raise ValueError("Invalid policy.")

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        policy_key = (
            "unified" if policy == "unified"
            else f"legacy_{mode}"
        )

        valid_priorities = self.scoring_policies[
            policy_key
        ]["priority_weights"]

        if priority == "custom":

            import math

            if policy != "unified":
                raise ValueError(
                    "Custom weights require unified scoring."
                )

            if not isinstance(custom_weights, dict):
                raise ValueError("Custom weights are required.")

            keys = {"quality", "speed", "memory"}

            if set(custom_weights) != keys:
                raise ValueError("Invalid custom weight keys.")

            values = {
                key: float(custom_weights[key])
                for key in keys
            }

            if any(
                not math.isfinite(v) or v < 0
                for v in values.values()
            ):
                raise ValueError("Invalid custom weights.")

            total = sum(values.values())

            if total <= 0 or not math.isfinite(total):
                raise ValueError("Invalid total weight.")

            active_weights = {
                key: value / total
                for key, value in values.items()
            }

        else:

            if priority not in valid_priorities:
                raise ValueError("Invalid priority.")

            active_weights = dict(valid_priorities[priority])

        if hardware_profile is None:
            hardware_profile = detect_hardware()

        warnings = list(
            hardware_profile.get("warnings", [])
        )

        if hardware_profile["source"] == "automatic":

            gpus = hardware_profile.get("gpus", [])

            if gpus:

                matching = [
                    gpu for gpu in gpus
                    if gpu["index"] == gpu_index
                ]

                if not matching:
                    raise ValueError("GPU index unavailable.")

                selected_gpu = matching[0]

                available_vram = selected_gpu[
                    "available_vram_gib"
                ]

                gpu_name = selected_gpu["name"]

            else:

                available_vram = 0
                gpu_name = "CPU only"

        else:

            available_vram = hardware_profile[
                "available_vram_gib"
            ]

            gpu_name = hardware_profile.get(
                "gpu_name", "Unknown GPU"
            )

        candidates = self.kb.get_candidates(mode)

        if policy == "unified":

            candidates = adapt_candidates(
                candidates,
                gpu_name,
                mode,
                self.project_dir
            )

            if candidates["prediction_status"].eq(
                "unknown_hardware"
            ).all():

                warnings.append(
                    "Target GPU performance is unknown. "
                    "Speed scoring uses reference benchmark times."
                )

                if (
                    max_training_minutes is not None
                    or max_latency_ms is not None
                ):
                    raise ValueError(
                        "Target time constraints require a "
                        "supported GPU performance profile."
                    )

            elif candidates["prediction_status"].eq(
                "analytical_estimate"
            ).any():

                warnings.append(
                    "Target execution times are uncalibrated "
                    "analytical estimates, not measured results."
                )

        if (
            mode == "deployment"
            and policy == "legacy"
            and "throughput_samples_per_second"
                not in candidates.columns
        ):

            throughput = self.kb.deployment[[
                "model_id",
                "deployment_format",
                "throughput_samples_per_second"
            ]]

            candidates = candidates.merge(
                throughput,
                on=["model_id", "deployment_format"],
                how="left",
                validate="one_to_one"
            )

        feasible, rejected = filter_candidates(
            candidates=candidates,
            available_vram_gib=available_vram,
            minimum_f1=minimum_f1,
            max_training_minutes=max_training_minutes,
            max_latency_ms=max_latency_ms,
            allowed_models=allowed_models,
            allowed_methods=allowed_methods,
            allowed_precisions=allowed_precisions
        )

        warnings.append(
            "Benchmarks were measured on NVIDIA Tesla T4 "
            "using SST-2."
        )

        warnings.append(
            "VRAM estimates use peak allocated memory "
            "plus a 15% heuristic margin. "
            "Actual device memory requirements may be higher."
        )

        warnings.append(
            "CPU and RAM feasibility thresholds "
            "have not been empirically established."
        )

        if "t4" not in gpu_name.lower():

            warnings.append(
                "Target hardware differs from benchmark "
                "hardware. Resource and speed estimates "
                "are not hardware-specific measurements."
            )

        response = {
            "advisor_version": "3.0",
            "mode": mode,
            "priority": priority,
            "optimization_weights": active_weights,
            "scoring_policy": policy,
            "target_gpu": gpu_name,
            "benchmark_gpu": "NVIDIA Tesla T4",
            "available_vram_gib": float(available_vram),
            "minimum_f1": float(minimum_f1),
            "total_candidates": len(candidates),
            "feasible_candidates": len(feasible),
            "rejected_candidates": len(rejected),
            "warnings": warnings,
            "recommendation": None,
            "alternatives": [],
            "rankings": [],
            "rejections": self.records(rejected)
        }

        if feasible.empty:

            response["status"] = "no_feasible_candidate"

            response["message"] = (
                "No measured configuration satisfies "
                "all supplied constraints."
            )

            if available_vram == 0:

                response["message"] = (
                    "No GPU memory available. "
                    "CPU-only execution is not benchmarked. "
                    "Supply a manual target GPU profile "
                    "to obtain reference recommendations."
                )

            response["minimum_catalogue_vram_gib"] = float(
                candidates["estimated_vram_gib"].min()
            )

            return response

        ranked = score_candidates(
            candidates=feasible,
            mode=mode,
            priority=priority,
            normalization_reference=self.kb.normalization,
            scoring_policies=self.scoring_policies,
            policy=policy,
            custom_weights=(
                active_weights if priority == "custom" else None
            )
        )

        ranked["remaining_vram_gib"] = (
            available_vram
            - ranked["estimated_vram_gib"]
        )

        ranked["estimated_memory_utilization_pct"] = (
            100
            * ranked["estimated_vram_gib"]
            / available_vram
        )

        records = self.records(ranked)

        response["status"] = "success"

        response["recommendation"] = records[0]

        response["alternatives"] = records[1:top_k]

        response["rankings"] = records

        response["message"] = (
            "Recommendation generated from "
            "measured validation benchmarks."
        )

        return response
