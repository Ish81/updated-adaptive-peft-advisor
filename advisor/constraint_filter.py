
import math
import pandas as pd


def filter_candidates(
    candidates,
    available_vram_gib,
    minimum_f1=0.0,
    max_training_minutes=None,
    max_latency_ms=None,
    allowed_models=None,
    allowed_methods=None,
    allowed_precisions=None
):

    available_vram_gib = float(available_vram_gib)
    minimum_f1 = float(minimum_f1)

    if (
        not math.isfinite(available_vram_gib)
        or available_vram_gib < 0
    ):
        raise ValueError("Invalid VRAM budget.")

    if not 0 <= minimum_f1 <= 1:
        raise ValueError("Minimum F1 must be between 0 and 1.")

    for value in [
        max_training_minutes,
        max_latency_ms
    ]:
        if value is not None:
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Invalid time constraint.")

    modes = candidates["candidate_type"].unique()

    if len(modes) != 1:
        raise ValueError(
            "Filter training and deployment separately."
        )

    mode = modes[0]

    if mode == "training":
        if max_latency_ms is not None or allowed_precisions is not None:
            raise ValueError("Deployment-only constraint supplied.")

    if mode == "deployment" and max_training_minutes is not None:
        raise ValueError("Training-only constraint supplied.")

    feasible_indices = []
    rejected_records = []

    for index, row in candidates.iterrows():

        reasons = []

        if row["estimated_vram_gib"] > available_vram_gib:
            reasons.append("insufficient_vram")

        if row["ranking_f1"] < minimum_f1:
            reasons.append("below_minimum_f1")

        if allowed_models is not None:
            if row["model"] not in allowed_models:
                reasons.append("model_not_allowed")

        if allowed_methods is not None:
            if row["method"] not in allowed_methods:
                reasons.append("method_not_allowed")

        if mode == "training":

            if max_training_minutes is not None:

                if row["speed_metric"] > max_training_minutes * 60:
                    reasons.append("training_time_exceeded")

        if mode == "deployment":

            if max_latency_ms is not None:

                if row["speed_metric"] > max_latency_ms:
                    reasons.append("latency_exceeded")

            if allowed_precisions is not None:

                if row["deployment_format"] not in allowed_precisions:
                    reasons.append("precision_not_allowed")

        if reasons:

            rejected_records.append({
                "candidate_id": row["candidate_id"],
                "model": row["model"],
                "method": row["method"],
                "estimated_vram_gib": row["estimated_vram_gib"],
                "ranking_f1": row["ranking_f1"],
                "rejection_reasons": reasons
            })

        else:

            feasible_indices.append(index)

    feasible = candidates.loc[
        feasible_indices
    ].copy()

    rejected = pd.DataFrame(
        rejected_records
    )

    return feasible, rejected
