import os
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, UnidentifiedImageError


PROJECT_DIR = Path(__file__).resolve().parent

WORKFLOWS = {
    "BeachLitter": {
        "purpose": "Binary artificial-litter segmentation in beach photographs.",
        "artifact_env": "BEACHLITTER_MODEL_PATH",
        "default_artifact": "models/beachlitter_rtrees.yml",
        "limitation": "The reported baseline is weak; treat it as an experimental prototype.",
    },
    "StreetView-Waste Overflow": {
        "purpose": "Segmentation of visible waste overflow around waste containers.",
        "artifact_env": "STREETVIEW_MODEL_PATH",
        "default_artifact": "models/streetview_overflow_rtrees.yml",
        "limitation": (
            "The reported ROI metrics use annotated container boxes. Arbitrary uploads "
            "need a user-defined ROI or a separate container detector."
        ),
    },
    "TACO": {
        "purpose": "Instance segmentation of litter using 10 grouped classes.",
        "artifact_env": "TACO_MODEL_PATH",
        "default_artifact": "models/taco_maskrcnn.pth",
        "limitation": "The reported test metrics are modest prototype results.",
    },
}


def artifact_path(workflow):
    config = WORKFLOWS[workflow]
    configured = os.environ.get(config["artifact_env"], config["default_artifact"])
    path = Path(configured).expanduser()
    return path if path.is_absolute() else PROJECT_DIR / path


def show_streetview_roi(image):
    st.markdown("#### Define the analysis region")
    st.caption(
        "This rectangle is selected by you; it is not an automatically detected "
        "container or ground-truth box."
    )
    x_range = st.slider(
        "Horizontal range (%)", 0, 100, (10, 90), key="streetview_x_range"
    )
    y_range = st.slider(
        "Vertical range (%)", 0, 100, (10, 90), key="streetview_y_range"
    )

    left = round(image.width * x_range[0] / 100)
    right = round(image.width * x_range[1] / 100)
    top = round(image.height * y_range[0] / 100)
    bottom = round(image.height * y_range[1] / 100)
    if left >= right or top >= bottom:
        st.error("Choose a non-empty ROI by setting the range endpoints apart.")
        return

    preview = image.copy()
    ImageDraw.Draw(preview).rectangle(
        (left, top, right - 1, bottom - 1), outline="red", width=3
    )
    st.image(preview, caption="StreetView-Waste user-selected ROI", use_container_width=True)


st.set_page_config(page_title="Environmental Litter Assessment", page_icon="🌿")
st.title("Environmental Litter Assessment")
st.caption("Research prototype · separate workflows for separate datasets and models")

workflow = st.selectbox("Choose a task workflow", list(WORKFLOWS))
config = WORKFLOWS[workflow]
st.write(f"**Task:** {config['purpose']}")
st.info(config["limitation"])

path = artifact_path(workflow)
if path.is_file():
    st.warning(
        f"Artifact found at `{path}`, but model inference is not connected yet. "
        "This prototype will not substitute a different model or claim a prediction."
    )
else:
    st.warning(
        f"No model artifact found at `{path}`. Set `{config['artifact_env']}` to the "
        "local artifact path, or place the artifact at the default path. "
        "Large model files are intentionally not included in this repository."
    )

uploaded_file = st.file_uploader(
    "Upload an image to inspect", type=("jpg", "jpeg", "png", "webp")
)
if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        st.error(f"Could not read the uploaded image: {exc}")
    else:
        st.image(image, caption="Uploaded image", use_container_width=True)
        if workflow == "StreetView-Waste Overflow":
            show_streetview_roi(image)
        st.caption(
            "The app does not save uploaded images. Predictions and coverage metrics "
            "will appear here after the matching inference pipeline is integrated."
        )
