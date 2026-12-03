
from .performance_predictor import PerformancePredictor


def adapt_candidates(candidates, gpu_name, mode, project_dir):

    predictor = PerformancePredictor(project_dir)

    adapted = candidates.copy()

    adapted["reference_speed_metric"] = adapted["speed_metric"]

    predictions = [
        predictor.predict(
            gpu_name=gpu_name,
            reference_time=value,
            mode=mode
        )
        for value in adapted["speed_metric"]
    ]

    adapted["predicted_speed_metric"] = [
        p["predicted_time"] for p in predictions
    ]

    adapted["estimated_speedup"] = [
        p["estimated_speedup"] for p in predictions
    ]

    adapted["prediction_status"] = [
        p["status"] for p in predictions
    ]

    adapted["target_gpu"] = gpu_name

    adapted["speed_metric"] = (
        adapted["predicted_speed_metric"]
        .fillna(adapted["reference_speed_metric"])
    )

    if mode == "training":

        adapted["reference_training_time_minutes"] = (
            adapted["training_time_minutes"]
        )

        adapted["predicted_training_time_minutes"] = (
            adapted["predicted_speed_metric"] / 60
        )

        adapted["training_time_minutes"] = (
            adapted["speed_metric"] / 60
        )

        adapted["training_time_seconds"] = (
            adapted["speed_metric"]
        )

    else:

        adapted["reference_mean_latency_ms"] = (
            adapted["mean_latency_ms"]
        )

        adapted["predicted_mean_latency_ms"] = (
            adapted["predicted_speed_metric"]
        )

        adapted["mean_latency_ms"] = (
            adapted["speed_metric"]
        )

    return adapted
