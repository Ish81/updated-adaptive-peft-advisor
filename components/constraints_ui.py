
import streamlit as st


def render_constraint_inputs(backend):

    st.sidebar.divider()

    st.sidebar.header("Recommendation settings")

    mode_label = st.sidebar.radio(
        "Recommendation mode",
        ["Fine-tuning", "Deployment"]
    )

    mode = (
        "training"
        if mode_label == "Fine-tuning"
        else "deployment"
    )

    priority_labels = {
        "balanced": "Balanced",
        "performance": "Model quality",
        "speed": "Execution speed",
        "memory": "Memory efficiency"
    }

    priority = st.sidebar.selectbox(
        "Optimization priority",
        list(priority_labels),
        format_func=lambda x: priority_labels[x]
    )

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

            max_training_minutes = (
                st.sidebar.number_input(
                    "Maximum training time (minutes)",
                    min_value=1.0,
                    value=60.0
                )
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

    methods = sorted(
        candidates["method"].unique().tolist()
    )

    st.sidebar.subheader("Advanced filters")

    allowed_models = st.sidebar.multiselect(
        "Allowed models",
        models,
        default=models,
        key=f"models_{mode}"
    )

    allowed_methods = st.sidebar.multiselect(
        "Allowed PEFT methods",
        methods,
        default=methods,
        key=f"methods_{mode}"
    )

    allowed_precisions = None

    if mode == "deployment":

        precisions = sorted(
            candidates["deployment_format"]
            .dropna()
            .unique()
            .tolist()
        )

        allowed_precisions = st.sidebar.multiselect(
            "Allowed deployment precisions",
            precisions,
            default=precisions
        )

    valid = bool(allowed_models and allowed_methods)

    if mode == "deployment":

        valid = valid and bool(allowed_precisions)

    if not valid:

        st.sidebar.warning(
            "Select at least one option in each active filter."
        )

    return {

        "mode": mode,
        "priority": priority,
        "minimum_f1": minimum_f1,

        "max_training_minutes":
            max_training_minutes,

        "max_latency_ms":
            max_latency_ms,

        "allowed_models":
            allowed_models,

        "allowed_methods":
            allowed_methods,

        "allowed_precisions":
            allowed_precisions,

        "valid": valid
    }
