
import streamlit as st
import plotly.express as px


def render_benchmarks(backend, response):

    mode = response["mode"]

    candidates = backend.candidates(mode)

    feasible_ids = {
        row["candidate_id"]
        for row in response.get("rankings", [])
    }

    candidates["feasibility"] = (
        candidates["candidate_id"].apply(
            lambda cid:
                "Feasible"
                if cid in feasible_ids
                else "Rejected"
        )
    )

    candidates["validation_f1_pct"] = (
        100 * candidates["ranking_f1"]
    )

    recommendation = (
        response.get("recommendation") or {}
    )

    selected_id = recommendation.get("candidate_id")

    candidates["selected"] = (
        candidates["candidate_id"].apply(
            lambda cid:
                "Recommended"
                if cid == selected_id
                else "Other"
        )
    )

    st.subheader("Quality versus memory")

    fig = px.scatter(
        candidates,
        x="estimated_vram_gib",
        y="validation_f1_pct",
        color="model",
        symbol="selected",
        hover_data=[
            "candidate_id",
            "method",
            "feasibility"
        ],
        labels={
            "estimated_vram_gib": "Estimated VRAM (GiB)",
            "validation_f1_pct": "Validation F1 (%)"
        }
    )

    fig.update_traces(
        marker=dict(size=13)
    )

    fig.add_vline(
        x=response["available_vram_gib"],
        line_dash="dash",
        annotation_text="VRAM budget"
    )

    fig.update_layout(height=450)

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.subheader("Quality versus execution speed")

    speed_column = (
        "training_time_minutes"
        if mode == "training"
        else "mean_latency_ms"
    )

    speed_label = (
        "Training time (minutes)"
        if mode == "training"
        else "Mean latency (ms)"
    )

    fig2 = px.scatter(
        candidates,
        x=speed_column,
        y="validation_f1_pct",
        color="model",
        symbol="selected",
        hover_data=[
            "candidate_id",
            "method",
            "estimated_vram_gib",
            "feasibility"
        ],
        labels={
            speed_column: speed_label,
            "validation_f1_pct": "Validation F1 (%)"
        }
    )

    fig2.update_traces(
        marker=dict(size=13)
    )

    fig2.update_layout(height=450)

    st.plotly_chart(
        fig2,
        width="stretch"
    )

    st.caption(
        "All measurements originate from the empirical "
        "Tesla T4 benchmark catalogue. These charts "
        "do not represent new target-hardware measurements."
    )
