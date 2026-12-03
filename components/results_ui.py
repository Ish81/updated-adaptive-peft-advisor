
import streamlit as st
import pandas as pd
import plotly.graph_objects as go


def render_recommendation(response):

    rec = response["recommendation"]

    mode = response["mode"]

    with st.container(border=True):

        st.caption("RECOMMENDED CONFIGURATION")

        st.header(rec["model"])

        st.write(
            f"**{rec['method']}**"
        )

        if mode == "training":
            st.caption(
                f"Rank {int(rec['rank'])} · "
                f"Alpha {int(rec['alpha'])} · "
                f"Dropout {rec['dropout']}"
            )

        st.caption(
            f"Selected from "
            f"{response['feasible_candidates']} "
            f"feasible configurations"
        )

    if mode == "deployment":

        st.markdown(
            f"**Deployment precision:** "
            f"{rec['deployment_format']}"
        )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Advisor score",
        f"{rec['advisor_score']:.2f}/100"
    )

    c2.metric(
        "Validation F1",
        f"{100 * rec['ranking_f1']:.2f}%"
    )

    c3.metric(
        "Estimated VRAM",
        f"{rec['estimated_vram_gib']:.2f} GiB"
    )

    if mode == "training":

        c4.metric(
            (
                "Estimated training time"
                if rec.get("prediction_status") == "analytical_estimate"
                else "Reference training time"
            ),
            f"{rec['training_time_minutes']:.2f} min"
        )

    else:

        c4.metric(
            (
                "Estimated mean latency"
                if rec.get("prediction_status") == "analytical_estimate"
                else "Reference mean latency"
            ),
            f"{rec['mean_latency_ms']:.2f} ms"
        )

    budget = response["available_vram_gib"]

    estimated = rec["estimated_vram_gib"]

    remaining = max(0, budget - estimated)

    utilization = (
        estimated / budget if budget > 0 else 0
    )

    st.markdown("#### GPU memory allocation estimate")

    st.progress(min(1.0, utilization))

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Available",
        f"{budget:.2f} GiB"
    )

    c2.metric(
        "Estimated requirement",
        f"{estimated:.2f} GiB"
    )

    c3.metric(
        "Estimated headroom",
        f"{remaining:.2f} GiB"
    )

    st.caption(
        "Estimated requirement includes a 15% margin "
        "over measured Tesla T4 peak allocated memory."
    )

    st.markdown("#### Score breakdown")

    fig = go.Figure(
        go.Bar(
            x=[
                rec["quality_contribution"],
                rec["speed_contribution"],
                rec["memory_contribution"]
            ],
            y=[
                "Quality",
                "Speed",
                "Memory"
            ],
            orientation="h",
            marker_color=[
                "#6366F1",
                "#06B6D4",
                "#10B981"
            ],
            texttemplate="%{x:.2f}",
            textposition="auto"
        )
    )

    fig.update_layout(
        height=270,
        xaxis_title="Contribution to advisor score",
        margin=dict(l=10, r=10, t=10, b=10)
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        f"Feasible candidates: "
        f"{response['feasible_candidates']} / "
        f"{response['total_candidates']}"
    )


def render_rankings(response):

    st.subheader("Feasible configuration rankings")

    rankings = pd.DataFrame(
        response.get("rankings", [])
    )

    if rankings.empty:

        st.info("No feasible configurations.")

        return

    columns = [
        "ranking_position",
        "candidate_id",
        "model",
        "method",
        "rank",
        "ranking_f1",
        "estimated_vram_gib",
        "advisor_score"
    ]

    if response["mode"] == "training":

        columns.append("training_time_minutes")

    else:

        columns.extend([
            "deployment_format",
            "mean_latency_ms"
        ])

    table = rankings[columns].copy()

    table = table.rename(columns={
        "ranking_position": "Position",
        "rank": "LoRA rank",
        "candidate_id": "Candidate ID",
        "model": "Model",
        "method": "PEFT method",
        "ranking_f1": "Validation F1",
        "estimated_vram_gib": "Estimated VRAM (GiB)",
        "advisor_score": "Advisor score",
        "training_time_minutes": "Scoring time (min)",
        "deployment_format": "Precision",
        "mean_latency_ms": "Scoring latency (ms)"
    })

    table.index = range(1, len(table) + 1)

    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={
            "Position": st.column_config.NumberColumn(
                "Rank",
                format="%d"
            ),
            "Advisor score": st.column_config.ProgressColumn(
                "Advisor score",
                min_value=0,
                max_value=100,
                format="%.2f"
            ),
            "Validation F1": st.column_config.NumberColumn(
                "Validation F1",
                format="%.4f"
            ),
            "Estimated VRAM (GiB)": st.column_config.NumberColumn(
                "Estimated VRAM (GiB)",
                format="%.2f"
            )
        }
    )

    st.download_button(
        "Download rankings CSV",
        data=rankings.to_csv(index=False),
        file_name="advisor_rankings.csv",
        mime="text/csv"
    )


def render_rejections(response):

    st.subheader("Rejected configurations")

    rejected = pd.DataFrame(
        response.get("rejections", [])
    )

    if rejected.empty:

        st.success("No configurations rejected.")

        return

    if "rejection_reasons" in rejected:

        rejected["rejection_reasons"] = (
            rejected["rejection_reasons"].apply(str)
        )

    st.dataframe(
        rejected,
        width="stretch",
        hide_index=True
    )


def render_alternatives(response):

    st.subheader("Alternative configurations")

    alternatives = response.get("alternatives", [])[:3]

    if not alternatives:

        st.info("No additional feasible configurations.")

        return

    best = response["recommendation"]

    alternative_columns = st.columns(len(alternatives))

    for alternative, column in zip(
        alternatives, alternative_columns
    ):

        with column, st.container(border=True):

            st.markdown(
                f"**#{alternative['ranking_position']} — "
                f"{alternative['model']}**"
            )

            st.caption(alternative["method"])

            if response["mode"] == "deployment":

                st.write(
                    "Precision:",
                    alternative["deployment_format"]
                )

            c1 = st.container()
            c2 = st.container()
            c3 = st.container()

            c1.metric(
                "Advisor score",
                f"{alternative['advisor_score']:.2f}",
                delta=f"{alternative['advisor_score'] - best['advisor_score']:+.2f}"
            )

            c2.metric(
                "Validation F1",
                f"{100 * alternative['ranking_f1']:.2f}%",
                delta=f"{100 * (alternative['ranking_f1'] - best['ranking_f1']):+.2f} pp"
            )

            c3.metric(
                "Estimated VRAM",
                f"{alternative['estimated_vram_gib']:.2f} GiB",
                delta=f"{alternative['estimated_vram_gib'] - best['estimated_vram_gib']:+.2f} GiB",
                delta_color="inverse"
            )

            st.caption(
                f"LoRA rank: {int(alternative['rank'])} | "
                f"Alpha: {int(alternative['alpha'])} | "
                f"Dropout: {alternative['dropout']}"
            )
