
import streamlit as st


def render_constraint_inputs(backend):

    st.sidebar.divider()
    st.sidebar.subheader("02 · Recommendation")

    mode_label = st.sidebar.radio(
        "Recommendation mode",
        ["Fine-tuning", "Deployment"],
        horizontal=True
    )

    mode = (
        "training"
        if mode_label == "Fine-tuning"
        else "deployment"
    )

    if mode == "training":
        st.sidebar.caption(
            "Select a model and fine-tuning configuration."
        )
    else:
        st.sidebar.caption(
            "Select an inference configuration and precision."
        )

    st.sidebar.divider()
    st.sidebar.subheader("03 · Optimization")

    priority_labels = {
        "balanced": "Balanced",
        "performance": "Model quality",
        "speed": "Execution speed",
        "memory": "Memory efficiency",
        "custom": "Custom weights"
    }

    priority = st.sidebar.selectbox(
        "Optimization priority",
        list(priority_labels),
        format_func=lambda x: priority_labels[x]
    )

    custom_weights = None
    weights_valid = True

    if priority == "custom":

        quality = st.sidebar.slider(
            "Model quality",
            0, 100, 60, 5
        )

        speed = st.sidebar.slider(
            "Execution speed",
            0, 100, 20, 5
        )

        memory = st.sidebar.slider(
            "Memory efficiency",
            0, 100, 20, 5
        )

        total = quality + speed + memory

        weights_valid = total > 0

        if weights_valid:

            custom_weights = {
                "quality": quality / total,
                "speed": speed / total,
                "memory": memory / total
            }

            st.sidebar.caption(
                f"Effective weights: "
                f"Quality {100 * quality / total:.1f}% · "
                f"Speed {100 * speed / total:.1f}% · "
                f"Memory {100 * memory / total:.1f}%"
            )

        else:
            st.sidebar.error(
                "At least one weight must be greater than zero."
            )

    else:

        weights = backend.settings["priorities"][priority]

        st.sidebar.caption(
            f"Quality {100 * weights['quality']:.0f}% · "
            f"Speed {100 * weights['speed']:.0f}% · "
            f"Memory {100 * weights['memory']:.0f}%"
        )

    st.sidebar.divider()
    st.sidebar.subheader("04 · Constraints")

    minimum_f1 = st.sidebar.slider(
        "Minimum validation F1 (%)",
        min_value=0.0,
        max_value=100.0,
        value=90.0,
        step=0.5
    ) / 100

    max_training_minutes = None
    max_latency_ms = None

    if mode == "training":

        if st.sidebar.checkbox("Limit training time"):

            max_training_minutes = st.sidebar.number_input(
                "Maximum training time (minutes)",
                min_value=1.0,
                value=60.0
            )

    else:

        if st.sidebar.checkbox("Limit inference latency"):

            max_latency_ms = st.sidebar.number_input(
                "Maximum mean latency (ms)",
                min_value=1.0,
                value=100.0
            )

    candidates = backend.candidates(mode)

    models = sorted(
        candidates["model"].unique().tolist()
    )

    available_methods = candidates[
        "method"
    ].unique().tolist()

    preferred_order = [
        "LoRA",
        "QLoRA",
        "DoRA",
        "Optimized LoRA"
    ]

    methods = [
        method
        for method in preferred_order
        if method in available_methods
    ]

    methods += sorted(
        set(available_methods) - set(methods)
    )

    with st.sidebar.expander(
        "Advanced filters",
        expanded=True
    ):

        allowed_models = st.multiselect(
            "Allowed models",
            models,
            default=models,
            key=f"v2_models_{mode}"
        )

        allowed_methods = st.multiselect(
            "Allowed PEFT methods",
            methods,
            default=methods,
            key=f"v2_methods_{mode}"
        )

        allowed_precisions = None

        if mode == "deployment":

            st.caption(
                "Deployment benchmarks currently cover "
                "Optimized LoRA only. Switch to Fine-tuning "
                "to explore LoRA, QLoRA and DoRA."
            )

            precisions = sorted(
                candidates["deployment_format"]
                .dropna()
                .unique()
                .tolist()
            )

            allowed_precisions = st.multiselect(
                "Allowed deployment precisions",
                precisions,
                default=precisions,
                key="v2_precisions"
            )

    valid = bool(
        allowed_models
        and allowed_methods
        and weights_valid
    )

    if mode == "deployment":
        valid = valid and bool(allowed_precisions)

    if not valid:
        st.sidebar.warning(
            "Complete all active filters and weight settings."
        )

    return {
        "mode": mode,
        "priority": priority,
        "custom_weights": custom_weights,
        "minimum_f1": minimum_f1,
        "max_training_minutes": max_training_minutes,
        "max_latency_ms": max_latency_ms,
        "allowed_models": allowed_models,
        "allowed_methods": allowed_methods,
        "allowed_precisions": allowed_precisions,
        "valid": valid
    }
