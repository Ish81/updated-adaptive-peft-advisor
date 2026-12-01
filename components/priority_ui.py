
import streamlit as st
import plotly.graph_objects as go


def render_priority_weights(settings, priority):

    weights = settings["priorities"][priority]

    fig = go.Figure(
        go.Pie(
            labels=[
                "Model quality",
                "Execution speed",
                "Memory efficiency"
            ],
            values=[
                weights["quality"],
                weights["speed"],
                weights["memory"]
            ],
            hole=0.65,
            textinfo="label+percent",
            marker=dict(
                colors=[
                    "#6366F1",
                    "#06B6D4",
                    "#10B981"
                ]
            )
        )
    )

    fig.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )
