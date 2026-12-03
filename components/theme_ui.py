
import streamlit as st


def apply_modern_style():

    st.markdown(
        """
        <style>

        .block-container {
            max-width: 1440px;
            padding-top: 2.5rem;
            padding-bottom: 3rem;
        }

        h1 {
            font-size: 2.3rem !important;
            font-weight: 750 !important;
            letter-spacing: -0.045em;
        }

        h2, h3 {
            letter-spacing: -0.025em;
            font-weight: 650 !important;
        }

        [data-testid="stMetric"] {
            border: 1px solid rgba(128,128,128,0.20);
            border-radius: 16px;
            padding: 18px;
            min-height: 108px;
            box-shadow: 0 3px 12px rgba(0,0,0,0.025);
        }

        [data-testid="stMetricValue"] {
            font-weight: 700;
            letter-spacing: -0.035em;
        }

        [data-testid="stMetricLabel"] {
            font-size: 0.85rem;
        }

        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(128,128,128,0.15);
        }

        [data-testid="stSidebar"] h2 {
            font-size: 1.05rem !important;
        }

        .stButton > button,
        .stDownloadButton > button {
            border-radius: 10px;
            min-height: 42px;
            font-weight: 600;
            transition: all 0.15s ease;
        }

        .stButton > button:hover {
            transform: translateY(-1px);
        }

        [data-testid="stTabs"] button {
            font-weight: 550;
            padding: 10px 14px;
        }

        [data-testid="stDataFrame"] {
            border-radius: 12px;
            overflow: hidden;
        }

        .advisor-eyebrow {
            color: #818CF8;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.15em;
            text-transform: uppercase;
            margin-bottom: 0.5rem;
        }

        .advisor-subtitle {
            opacity: 0.72;
            font-size: 1.05rem;
            margin-bottom: 1.5rem;
        }

        @media (max-width: 768px) {

            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }

            h1 {
                font-size: 1.7rem !important;
            }

            [data-testid="stMetric"] {
                padding: 12px;
            }
        }

        </style>
        """,
        unsafe_allow_html=True
    )


def render_appearance_help():

    with st.sidebar.expander("Appearance"):

        st.write(
            "Light and dark themes are available."
        )

        st.caption(
            "Open the menu in the top-right corner, "
            "select Settings, then choose your theme."
        )
