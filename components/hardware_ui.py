
import streamlit as st


def render_hardware_inputs(backend):

    st.sidebar.subheader("01 · Target hardware")

    source = st.sidebar.radio(
        "Hardware source",
        ["Manual configuration", "Automatic detection"]
    )

    gpu_index = 0

    if source == "Automatic detection":

        st.sidebar.caption(
            "Detects the application server hardware, "
            "not the hardware of your browser."
        )

        if (
            "detected_hardware" not in st.session_state
            or st.sidebar.button("Refresh hardware")
        ):

            st.session_state.detected_hardware = (
                backend.detect()
            )

        profile = st.session_state.detected_hardware

        st.sidebar.metric(
            "Logical CPUs",
            profile.get("logical_cpus", 0)
        )

        ram = profile.get("available_ram_gib") or 0

        st.sidebar.metric(
            "Available RAM",
            f"{ram:.2f} GiB"
        )

        gpus = profile.get("gpus", [])

        if gpus:

            selected = st.sidebar.selectbox(
                "Select GPU",
                options=list(range(len(gpus))),
                format_func=lambda i: gpus[i]["name"]
            )

            gpu = gpus[selected]

            gpu_index = gpu.get("index", selected)

            st.sidebar.metric(
                "Available VRAM",
                f"{gpu['available_vram_gib']:.2f} GiB"
            )

        else:

            st.sidebar.warning(
                "No CUDA GPU detected on the application server."
            )

        return profile, gpu_index

    presets = {
        "Custom GPU": ("Custom GPU", 8.0, 8.0),
        "CPU only": ("CPU only", 0.0, 0.0),
        "4 GiB GPU": ("4 GiB GPU", 4.0, 4.0),
        "8 GiB GPU": ("8 GiB GPU", 8.0, 8.0),
        "Tesla T4": ("Tesla T4", 14.56, 14.0),
        "NVIDIA L4": ("NVIDIA L4", 24.0, 23.0),
        "L40S-24Q": ("L40S-24Q", 24.0, 23.0),
        "NVIDIA L40S": ("NVIDIA L40S", 48.0, 47.0),
        "RTX 3060 12GB": ("RTX 3060 12GB", 12.0, 11.0),
        "RTX 3090": ("RTX 3090", 24.0, 23.0),
        "RTX 4060": ("RTX 4060", 8.0, 7.0),
        "RTX 4090": ("RTX 4090", 24.0, 23.0),
        "A100 40 GB": ("A100 40 GB", 40.0, 39.0),
        "A100 80 GB": ("A100 80 GB", 80.0, 79.0),
        "H100 80 GB": ("H100 80 GB", 80.0, 79.0)
    }

    preset = st.sidebar.selectbox(
        "Target hardware",
        list(presets.keys())
    )

    name, total, available = presets[preset]

    gpu_name = st.sidebar.text_input(
        "GPU name",
        value=name,
        key=f"name_{preset}"
    )

    total_vram = st.sidebar.number_input(
        "Total VRAM (GiB)",
        min_value=0.0,
        max_value=256.0,
        value=float(total),
        step=0.5,
        key=f"total_{preset}"
    )

    available_vram = st.sidebar.number_input(
        "Available VRAM (GiB)",
        min_value=0.0,
        max_value=float(total_vram),
        value=min(float(available), float(total_vram)),
        step=0.5,
        key=f"available_{preset}_{total_vram}"
    )

    st.sidebar.caption(
        "Preset memory values are illustrative. "
        "Enter the actual available VRAM of your target GPU."
    )

    profile = backend.manual_profile(
        gpu_name=gpu_name,
        available_vram_gib=available_vram,
        total_vram_gib=total_vram
    )

    return profile, gpu_index
