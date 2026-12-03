
import streamlit as st
import plotly.graph_objects as go

from advisor.batch_size_optimizer import BatchSizeOptimizer


def render_hardware_performance(response, configuration):

    rec = response["recommendation"]
    mode = response["mode"]

    st.subheader("Hardware performance")

    status = rec.get("prediction_status", "unknown_hardware")

    with st.container(border=True):

        st.caption("TARGET HARDWARE")

        st.header(response["target_gpu"])

        if mode == "training":

            reference = rec.get(
                "reference_training_time_minutes"
            )

            predicted = rec.get(
                "predicted_training_time_minutes"
            )

            unit = "min"

        else:

            reference = rec.get(
                "reference_mean_latency_ms"
            )

            predicted = rec.get(
                "predicted_mean_latency_ms"
            )

            unit = "ms"

        speedup = rec.get("estimated_speedup")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Reference benchmark",
            f"{reference:.2f} {unit}"
            if reference is not None else "N/A"
        )

        c2.metric(
            "Target execution time",
            f"{predicted:.2f} {unit}"
            if predicted is not None else "Unknown"
        )

        c3.metric(
            "Estimated speedup",
            f"{speedup:.2f}×"
            if speedup is not None else "N/A"
        )

        if status == "analytical_estimate":

            st.caption(
                "Analytical estimate · Not experimentally calibrated"
            )

        elif status == "measured_reference":

            st.caption(
                "Reference hardware benchmark · Original configuration"
            )

        else:

            st.info(
                "Select a supported GPU model to enable "
                "target-specific performance prediction."
            )

        if reference is not None and predicted is not None:

            reduction = 100 * (
                1 - predicted / reference
            )

            fig = go.Figure(
                go.Bar(
                    x=[reference, predicted],
                    y=["Reference T4", "Target GPU"],
                    orientation="h",
                    marker_color=[
                        "#94A3B8",
                        "#6366F1"
                    ],
                    text=[
                        f"{reference:.2f} {unit}",
                        f"{predicted:.2f} {unit}"
                    ],
                    textposition="auto"
                )
            )

            fig.update_layout(
                height=200,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title=f"Execution time ({unit})",
                showlegend=False
            )

            st.plotly_chart(
                fig,
                width="stretch",
                theme="streamlit"
            )

            if reduction >= 0:
                st.write(
                    f"Estimated time reduction: **{reduction:.1f}%**"
                )
            else:
                st.write(
                    f"Estimated time increase: **{-reduction:.1f}%**"
                )

    if mode == "training" and configuration:

        render_batch_suggestion(response, configuration)


def render_batch_suggestion(response, configuration):

    training = configuration.get("training_config") or {}

    physical = training.get("physical_batch_size")
    effective = training.get("effective_batch_size")

    if not physical or not effective:
        return

    rec = response["recommendation"]

    suggestion = BatchSizeOptimizer.suggest(
        available_vram_gib=response["available_vram_gib"],
        reference_vram_gib=rec["estimated_vram_gib"],
        reference_batch_size=physical,
        effective_batch_size=effective
    )

    st.subheader("Adaptive batch size")

    with st.container(border=True):

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Original batch",
            physical
        )

        c2.metric(
            "Suggested batch",
            suggestion.get("suggested_batch_size") or "N/A"
        )

        c3.metric(
            "Gradient accumulation",
            suggestion.get("gradient_accumulation_steps") or "N/A"
        )

        c4.metric(
            "Effective batch",
            effective
        )

        st.caption(
            "Exploratory suggestion. Larger batches require "
            "GPU memory validation. Performance predictions "
            "and exported configurations still use the original "
            "benchmark batch size."
        )
