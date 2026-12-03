
import streamlit as st
import json
from pathlib import Path

from backend import ApplicationBackend

from components.performance_ui import (
    render_hardware_performance
)

from components.theme_ui import (
    apply_modern_style,
    render_appearance_help
)

from components.hardware_ui import (
    render_hardware_inputs
)

from components.constraints_ui import (
    render_constraint_inputs
)

from components.priority_ui import (
    render_priority_weights
)

from components.results_ui import (
    render_recommendation,
    render_alternatives,
    render_rankings,
    render_rejections
)

from components.configuration_ui import (
    render_configuration,
    render_generated_code
)

from components.benchmarks_ui import (
    render_benchmarks
)


st.set_page_config(
    page_title="Adaptive PEFT Advisor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_modern_style()


@st.cache_resource
def load_backend():

    return ApplicationBackend(
        Path(__file__).resolve().parent
    )


backend = load_backend()


# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown(
    '<div class="advisor-eyebrow">'
    'HARDWARE INTELLIGENCE WORKSPACE · V3.0'
    '</div>',
    unsafe_allow_html=True
)

st.title("Adaptive PEFT Advisor")

st.markdown(
    '<div class="advisor-subtitle">'
    'Find the right model, fine-tuning method and '
    'deployment configuration for your hardware.'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# Catalogue overview
# --------------------------------------------------

training = backend.candidates("training")
deployment = backend.candidates("deployment")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Language models",
    training["model"].nunique()
)

c2.metric(
    "Configurations",
    len(training) + len(deployment)
)

c3.metric(
    "Training profiles",
    len(training)
)

c4.metric(
    "Deployment profiles",
    len(deployment)
)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("Advisor workspace")

st.sidebar.caption(
    "Configure your resources and preferences."
)

hardware_profile, gpu_index = (
    render_hardware_inputs(backend)
)

constraints = render_constraint_inputs(backend)

valid = constraints.pop("valid")

request = {
    "hardware_profile": hardware_profile,
    "gpu_index": gpu_index,
    **constraints
}

request_signature = json.dumps(
    request,
    sort_keys=True,
    default=str
)

st.sidebar.divider()

generate = st.sidebar.button(
    "Generate recommendation",
    type="primary",
    width="stretch",
    disabled=not valid
)

render_appearance_help()

st.sidebar.caption("Adaptive PEFT Advisor · v3.0")


# --------------------------------------------------
# Recommendation generation
# --------------------------------------------------

if generate:

    try:

        with st.spinner(
            "Finding your optimal configuration..."
        ):

            output = backend.recommend(**request)

        st.session_state.advisor_output = output

        st.session_state.request_signature = (
            request_signature
        )

    except Exception as error:

        st.session_state.pop(
            "advisor_output", None
        )

        st.error(
            f"Recommendation failed: {error}"
        )


# --------------------------------------------------
# Initial dashboard
# --------------------------------------------------

if "advisor_output" not in st.session_state:

    st.divider()

    with st.container(border=True):

        st.subheader(
            "Your next configuration starts here"
        )

        st.write(
            "Choose your target hardware, select "
            "fine-tuning or deployment, and customize "
            "your optimization preferences."
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**01 · Configure**")
            st.caption(
                "Set available GPU memory and constraints."
            )

        with c2:
            st.markdown("**02 · Optimize**")
            st.caption(
                "Prioritize quality, speed or memory."
            )

        with c3:
            st.markdown("**03 · Export**")
            st.caption(
                "Get configurations and generated code."
            )

    st.subheader("Optimization profile")

    render_priority_weights(
        backend.settings,
        constraints["priority"],
        constraints["custom_weights"]
    )

    with st.expander("Available fine-tuning methods"):

        methods = sorted(
            training["method"].unique().tolist()
        )

        for method in methods:

            count = int(
                training["method"].eq(method).sum()
            )

            st.write(
                f"**{method}** — {count} configurations"
            )

    st.stop()


# --------------------------------------------------
# Prevent stale recommendations
# --------------------------------------------------

if (
    st.session_state.request_signature
    != request_signature
):

    st.session_state.pop(
        "advisor_output", None
    )

    st.info(
        "Your settings have changed. Generate a new "
        "recommendation to refresh the results."
    )

    render_priority_weights(
        backend.settings,
        constraints["priority"],
        constraints["custom_weights"]
    )

    st.stop()


output = st.session_state.advisor_output
response = output["response"]


# --------------------------------------------------
# No feasible configurations
# --------------------------------------------------

if response["status"] != "success":

    with st.container(border=True):

        st.subheader(
            "No matching configuration"
        )

        st.warning(
            response.get(
                "message",
                "No feasible configuration found."
            )
        )

        st.write(
            "Try increasing available VRAM, "
            "lowering the minimum F1 requirement "
            "or relaxing execution constraints."
        )

    with st.expander("Rejection details"):

        render_rejections(response)

    render_benchmarks(backend, response)

    st.stop()


# --------------------------------------------------
# Results navigation
# --------------------------------------------------

st.divider()

tabs = st.tabs([
    "Overview",
    "Rankings",
    "Configuration",
    "Generated code",
    "Benchmarks",
    "Explainability"
])


with tabs[0]:

    render_recommendation(response)

    st.divider()

    render_hardware_performance(
        response,
        output.get("configuration")
    )

    st.divider()

    render_alternatives(response)

    st.divider()

    st.subheader("Optimization profile")

    render_priority_weights(
        backend.settings,
        response["priority"],
        response.get("optimization_weights")
    )


with tabs[1]:

    render_rankings(response)

    with st.expander("Rejected configurations"):

        render_rejections(response)


with tabs[2]:

    render_configuration(output)


with tabs[3]:

    render_generated_code(output)


with tabs[4]:

    render_benchmarks(backend, response)


with tabs[5]:

    st.subheader("Why this configuration?")

    explanation = output["explanation"]

    if isinstance(explanation, dict):

        summary = explanation.get("summary")

        if summary:
            st.write(summary)

        with st.expander(
            "Detailed explanation",
            expanded=True
        ):

            st.json(explanation)

    else:

        st.write(explanation)

    st.download_button(
        "Download recommendation report",
        data=json.dumps(
            response,
            indent=2,
            allow_nan=False
        ),
        file_name="recommendation_report.json",
        mime="application/json"
    )


# --------------------------------------------------
# Methodology and limitations
# --------------------------------------------------

with st.expander(
    "Benchmark methodology and limitations"
):

    st.write(
        "The advisor ranks configurations using "
        "measured SST-2 sentiment classification "
        "benchmarks collected on NVIDIA Tesla T4."
    )

    st.write(
        "GPU memory estimates are not guarantees. "
        "Cross-hardware performance and generated "
        "GPU execution remain subject to validation."
    )

    for warning in response.get("warnings", []):

        st.caption(warning)


st.divider()

st.caption(
    "Adaptive PEFT Advisor v3.0 · "
    "Resource-aware model optimization"
)
