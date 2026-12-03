
import streamlit as st
import plotly.graph_objects as go


def render_priority_weights(
    settings,
    priority,
    custom_weights=None
):

    if priority == "custom":
        weights = custom_weights
    else:
        weights = settings["priorities"][priority]

    if not weights:
        st.info("Configure valid optimization weights.")
        return

    labels = [
        "Model quality",
        "Execution speed",
        "Memory efficiency"
    ]

    values = [
        weights["quality"],
        weights["speed"],
        weights["memory"]
    ]

    colors = [
        "#6366F1",
        "#06B6D4",
        "#10B981"
    ]

    columns = st.columns(3)

    for col, label, value in zip(
        columns, labels, values
    ):
        with col:
            st.metric(
                label,
                f"{100 * value:.1f}%"
            )
            st.progress(float(value))

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.78,
            textinfo="percent",
            marker=dict(
                colors=colors,
                line=dict(width=0)
            ),
            sort=False
        )
    )

    fig.update_layout(
        height=260,
        margin=dict(l=15, r=15, t=15, b=15),
        showlegend=True,
        legend=dict(
            orientation="h",
            y=-0.05,
            x=0.5,
            xanchor="center"
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        theme="streamlit"
    )
