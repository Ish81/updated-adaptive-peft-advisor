
def explain_recommendation(response):

    if response["status"] != "success":

        return {
            "status": response["status"],
            "summary": response["message"],
            "suggestions": [
                "Increase available GPU memory.",
                "Reduce the minimum validation F1.",
                "Relax model or method restrictions.",
                "Relax training time or latency constraints."
            ],
            "warnings": response["warnings"]
        }

    best = response["recommendation"]

    contributions = {
        "quality": best["quality_contribution"],
        "speed": best["speed_contribution"],
        "memory": best["memory_contribution"]
    }

    dominant = max(
        contributions,
        key=contributions.get
    )

    explanation = {
        "status": "success",

        "summary": (
            f"{best['model']} with {best['method']} "
            f"achieved the highest weighted advisor score "
            f"of {best['advisor_score']:.2f}/100 "
            f"among {response['feasible_candidates']} "
            f"feasible configurations."
        ),

        "optimization_priority": response["priority"],

        "dominant_score_component": dominant,

        "score_breakdown": contributions,

        "quality": {
            "validation_f1": best["ranking_f1"],
            "validation_accuracy": best["ranking_accuracy"]
        },

        "memory": {
            "measured_peak_vram_gib":
                best["measured_vram_gib"],

            "estimated_required_vram_gib":
                best["estimated_vram_gib"],

            "available_vram_gib":
                response["available_vram_gib"],

            "remaining_vram_gib":
                best["remaining_vram_gib"],

            "estimated_utilization_pct":
                best["estimated_memory_utilization_pct"]
        },

        "speed": {
            "benchmark_value": best["speed_metric"],
            "unit": best["speed_metric_unit"]
        },

        "alternatives": [],

        "warnings": response["warnings"]
    }

    if response["mode"] == "deployment":

        explanation["deployment_format"] = (
            best["deployment_format"]
        )

    for alternative in response["alternatives"]:

        explanation["alternatives"].append({
            "model": alternative["model"],
            "method": alternative["method"],

            "deployment_format":
                alternative.get("deployment_format"),

            "advisor_score":
                alternative["advisor_score"],

            "score_difference":
                alternative["advisor_score"]
                - best["advisor_score"],

            "f1_difference":
                alternative["ranking_f1"]
                - best["ranking_f1"],

            "memory_difference_gib":
                alternative["estimated_vram_gib"]
                - best["estimated_vram_gib"],

            "speed_difference":
                alternative["speed_metric"]
                - best["speed_metric"],

            "speed_unit":
                alternative["speed_metric_unit"]
        })

    return explanation
