
import streamlit as st
import json


def render_configuration(output):

    config = output.get("configuration")

    if config is None:

        st.info("No configuration available.")

        return

    st.subheader("PEFT configuration")

    peft = config["peft_config"]

    c1, c2, c3 = st.columns(3)

    c1.metric("LoRA rank", peft["r"])

    c2.metric("LoRA alpha", peft["lora_alpha"])

    c3.metric(
        "Dropout",
        peft["lora_dropout"]
    )

    st.write(
        "**Target modules:**",
        peft.get("target_modules", [])
    )

    st.write(
        "**DoRA enabled:**",
        peft.get("use_dora", False)
    )

    training = config.get("training_config") or {}

    if training:

        st.markdown("#### Training hyperparameters")

        st.json(training)

    if config.get("training_quantization"):

        st.markdown("#### Training quantization")

        st.json(config["training_quantization"])

    if config.get("deployment_config"):

        st.markdown("#### Deployment configuration")

        st.json(config["deployment_config"])

    with st.expander("Complete configuration JSON"):

        st.json(config)

    st.download_button(
        "Download configuration JSON",
        data=json.dumps(
            config,
            indent=2,
            allow_nan=False
        ),
        file_name="recommended_configuration.json",
        mime="application/json"
    )


def render_generated_code(output):

    code = output.get("generated_code")

    if not code:

        st.info("No initialization code available.")

        return

    st.subheader("Generated Hugging Face code")

    st.warning(
        "This is model and PEFT initialization code, "
        "not a complete training pipeline. "
        "GPU execution has not yet been verified."
    )

    st.code(code, language="python")

    st.download_button(
        "Download Python code",
        data=code,
        file_name="recommended_configuration.py",
        mime="text/x-python"
    )
