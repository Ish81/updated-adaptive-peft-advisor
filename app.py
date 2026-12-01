
import streamlit as st
import json
from pathlib import Path

from backend import ApplicationBackend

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
    page_title="Adaptive SLM-PEFT Advisor",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_backend():

    return ApplicationBackend(
        Path(__file__).resolve().parent
    )


backend = load_backend()


st.title("Adaptive SLM-PEFT Deployment Advisor")

st.caption(
    "Resource-aware model selection, parameter-efficient "
    "fine-tuning and deployment optimization"
)

st.info(
    "Research scope: SST-2 binary sentiment classification. "
    "Recommendations are based on empirical Tesla T4 benchmarks."
)


c1, c2, c3, c4 = st.columns(4)

c1.metric("Language models", 4)

c2.metric("Training candidates", 16)

c3.metric("Deployment candidates", 12)

c4.metric("PEFT techniques", 3)


hardware_profile, gpu_index = render_hardware_inputs(
    backend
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

if generate:

    try:

        with st.spinner(
            "Evaluating feasible configurations..."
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


if "advisor_output" not in st.session_state:

    st.subheader("Configure your target hardware")

    st.write(
        "Choose a hardware profile, recommendation mode "
        "and optimization priority using the sidebar."
    )

    st.markdown("#### Selected optimization weights")

    render_priority_weights(
        backend.settings,
        constraints["priority"]
    )

    st.stop()


if (
    st.session_state.request_signature
    != request_signature
):

    st.warning(
        "Input settings have changed. Generate a new "
        "recommendation to update the displayed results."
    )

    st.stop()


output = st.session_state.advisor_output

response = output["response"]


if response["status"] != "success":

    st.warning(
        response.get(
            "message",
            "No feasible configuration found."
        )
    )

    st.write(
        "Try increasing available VRAM, lowering the "
        "minimum F1 requirement or relaxing execution constraints."
    )

    st.json(output["explanation"])

    render_rejections(response)

    render_benchmarks(backend, response)

    st.stop()


tabs = st.tabs([
    "Recommendation",
    "Rankings",
    "PEFT configuration",
    "Generated code",
    "Benchmarks",
    "Explainability"
])


with tabs[0]:

    render_recommendation(response)

    render_alternatives(response)

    st.markdown("#### Optimization weights")

    render_priority_weights(
        backend.settings,
        response["priority"]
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

    st.subheader("Recommendation explanation")

    explanation = output["explanation"]

    if isinstance(explanation, dict):

        summary = explanation.get("summary")

        if summary:

            st.write(summary)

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


with st.expander("Research limitations and warnings"):

    for warning in response.get("warnings", []):

        st.warning(warning)

    st.write(
        "GPU memory estimates are not guarantees. "
        "Cross-hardware performance and generated "
        "GPU execution remain subject to validation."
    )

st.divider()

st.caption(
    "Adaptive SLM-PEFT Advisor | "
    "Empirical resource-aware recommendation system"
)
