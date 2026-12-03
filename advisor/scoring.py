
import numpy as np
import pandas as pd


def normalize(
    values,
    minimum,
    maximum,
    higher_is_better=True
):

    values = np.asarray(values, dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite metric values.")

    if not np.isfinite([minimum, maximum]).all():
        raise ValueError("Invalid reference range.")

    if maximum < minimum:
        raise ValueError("Invalid reference boundaries.")

    if np.isclose(maximum, minimum):
        return np.ones_like(values)

    normalized = (
        (values - minimum)
        / (maximum - minimum)
    )

    if not higher_is_better:
        normalized = 1 - normalized

    return np.clip(normalized, 0, 1)


def score_candidates(
    candidates,
    mode,
    priority,
    normalization_reference,
    scoring_policies,
    policy="unified",
    custom_weights=None
):

    if mode not in ["training", "deployment"]:
        raise ValueError("Invalid recommendation mode.")

    if policy not in ["unified", "legacy"]:
        raise ValueError("Invalid scoring policy.")

    scored = candidates.copy()

    if scored.empty:
        return scored.assign(
            advisor_score=pd.Series(dtype=float),
            ranking_position=pd.Series(dtype=int)
        )

    if not scored["candidate_type"].eq(mode).all():
        raise ValueError("Mixed recommendation modes.")

    if policy == "unified":

        settings = scoring_policies["unified"]

        weights = dict(settings["priority_weights"])

        if priority == "custom":

            if custom_weights is None:
                raise ValueError("Custom weights are required.")

            required = {"quality", "speed", "memory"}

            if set(custom_weights) != required:
                raise ValueError("Invalid custom weight keys.")

            values = np.array([
                custom_weights["quality"],
                custom_weights["speed"],
                custom_weights["memory"]
            ], dtype=float)

            if not np.isfinite(values).all():
                raise ValueError("Weights must be finite.")

            if (values < 0).any() or values.sum() <= 0:
                raise ValueError(
                    "Weights must be nonnegative with a positive sum."
                )

            values = values / values.sum()

            weights["custom"] = dict(
                zip(["quality", "speed", "memory"], values)
            )

        if priority not in weights:
            raise ValueError("Invalid optimization priority.")

        reference = normalization_reference[mode]

        quality = (
            0.7 * scored["ranking_f1"]
            + 0.3 * scored["ranking_accuracy"]
        )

        scored["quality_normalized"] = normalize(
            quality,
            reference["quality"]["min"],
            reference["quality"]["max"]
        )

        scored["speed_normalized"] = normalize(
            scored["speed_metric"],
            reference["speed"]["min"],
            reference["speed"]["max"],
            higher_is_better=False
        )

        scored["memory_normalized"] = normalize(
            scored["measured_vram_gib"],
            reference["memory"]["min"],
            reference["memory"]["max"],
            higher_is_better=False
        )

    elif mode == "training":

        settings = scoring_policies["legacy_training"]

        weights = settings["priority_weights"]

        if priority not in weights:
            raise ValueError("Invalid training priority.")

        reference = normalization_reference["training"]

        quality = (
            0.7 * scored["ranking_f1"]
            + 0.3 * scored["ranking_accuracy"]
        )

        scored["quality_normalized"] = normalize(
            quality,
            reference["quality"]["min"],
            reference["quality"]["max"]
        )

        scored["speed_normalized"] = normalize(
            scored["speed_metric"],
            reference["speed"]["min"],
            reference["speed"]["max"],
            higher_is_better=False
        )

        scored["memory_normalized"] = normalize(
            scored["measured_vram_gib"],
            reference["memory"]["min"],
            reference["memory"]["max"],
            higher_is_better=False
        )

    else:

        settings = scoring_policies["legacy_deployment"]

        weights = settings["priority_weights"]

        if priority not in weights:
            raise ValueError("Invalid legacy deployment priority.")

        quality = scored["ranking_f1"]

        if "throughput_samples_per_second" not in scored.columns:
            raise ValueError(
                "Measured throughput required for legacy scoring."
            )

        speed = scored["throughput_samples_per_second"]

        memory = scored["measured_vram_gib"]

        scored["quality_normalized"] = normalize(
            quality,
            quality.min(),
            quality.max()
        )

        scored["speed_normalized"] = normalize(
            speed,
            speed.min(),
            speed.max()
        )

        scored["memory_normalized"] = normalize(
            memory,
            memory.min(),
            memory.max(),
            higher_is_better=False
        )

    active_weights = weights[priority]

    if not np.isclose(
        sum(active_weights.values()), 1
    ):
        raise ValueError("Priority weights must sum to 1.")

    scored["quality_contribution"] = (
        100
        * active_weights["quality"]
        * scored["quality_normalized"]
    )

    scored["speed_contribution"] = (
        100
        * active_weights["speed"]
        * scored["speed_normalized"]
    )

    scored["memory_contribution"] = (
        100
        * active_weights["memory"]
        * scored["memory_normalized"]
    )

    scored["advisor_score"] = (
        scored["quality_contribution"]
        + scored["speed_contribution"]
        + scored["memory_contribution"]
    )

    scored["priority"] = priority
    scored["scoring_policy"] = policy

    scored = scored.sort_values(
        [
            "advisor_score",
            "ranking_f1",
            "estimated_vram_gib",
            "candidate_id"
        ],
        ascending=[False, False, True, True]
    ).reset_index(drop=True)

    scored["ranking_position"] = np.arange(
        1, len(scored) + 1
    )

    return scored
