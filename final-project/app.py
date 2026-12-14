import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, UnidentifiedImageError

from inference import (
    STREETVIEW_SIZE,
    load_rtrees_model,
    load_taco_model,
    model_modified_time,
    predict_rtrees_mask,
    predict_taco_instances,
)


st.set_page_config(page_title="Environmental Litter Assessment", page_icon="🌿")

PROJECT_DIR = Path(__file__).resolve().parent
WORKFLOWS = {
    "BeachLitter": {
        "purpose": "Binary artificial-litter segmentation in beach photographs.",
        "artifact_env": "BEACHLITTER_MODEL_PATH",
        "default_artifact": "models/beachlitter_random_forest_texture.xml",
        "limitation": (
            "The baseline has weak reported results. Its default vote threshold "
            "of 0.95 was selected using validation data."
        ),
    },
    "StreetView-Waste Overflow": {
        "purpose": "Segmentation of visible waste overflow around waste containers.",
        "artifact_env": "STREETVIEW_MODEL_PATH",
        "default_artifact": "models/streetview_waste_overflow_rtrees_expanded.xml",
        "limitation": (
            "Select an ROI yourself; the annotated container boxes used in evaluation "
            "are not available for arbitrary uploads. The notebook's known saved "
            "artifact is the expanded model, which was not evaluated on the test set; "
            "the project report selected the original pilot model."
        ),
    },
    "TACO": {
        "purpose": "Instance segmentation of litter using 10 grouped classes.",
        "artifact_env": "TACO_MODEL_PATH",
        "default_artifact": (
            "models/taco_maskrcnn/highres_finetune/augmentation/"
            "augmented_finetune_epoch_1.pth"
        ),
        "limitation": (
            "Reported test metrics are modest prototype results. PyTorch and "
            "Torchvision are required for this workflow."
        ),
    },
}


@st.cache_resource(show_spinner="Loading OpenCV model...")
def cached_rtrees_model(path, modified_time):
    return load_rtrees_model(path)


@st.cache_resource(show_spinner="Loading TACO model...")
def cached_taco_model(path, modified_time):
    return load_taco_model(path)


def artifact_path(workflow):
    config = WORKFLOWS[workflow]
    configured = os.environ.get(config["artifact_env"], config["default_artifact"])
    path = Path(configured).expanduser()
    return path if path.is_absolute() else PROJECT_DIR / path


def select_streetview_roi(image):
    st.markdown("#### Define the analysis region")
    st.caption(
        "This rectangle is selected by you; it is not an automatically detected "
        "container or a ground-truth box."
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
        return None

    preview = image.copy()
    ImageDraw.Draw(preview).rectangle(
        (left, top, right - 1, bottom - 1), outline="red", width=3
    )
    st.image(
        preview,
        caption="StreetView-Waste user-selected ROI",
        use_container_width=True,
    )
    return x_range[0] / 100, y_range[0] / 100, x_range[1] / 100, y_range[1] / 100


def overlay_binary_mask(image, mask, roi=None):
    mask_image = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        image.size, Image.Resampling.NEAREST
    )
    full_mask = np.asarray(mask_image) > 0
    pixels = np.asarray(image).copy()
    highlight = pixels.copy()
    highlight[full_mask] = (255, 54, 54)
    result = Image.blend(Image.fromarray(pixels), Image.fromarray(highlight), 0.45)
    if roi is not None:
        x0, y0, x1, y1 = roi
        draw = ImageDraw.Draw(result)
        draw.rectangle(
            (
                round(x0 * image.width),
                round(y0 * image.height),
                round(x1 * image.width) - 1,
                round(y1 * image.height) - 1,
            ),
            outline="blue",
            width=3,
        )
    return result


def overlay_taco_instances(image, scores, labels, boxes, masks, class_names, cutoff):
    pixels = np.asarray(image).copy()
    combined_mask = np.zeros(pixels.shape[:2], dtype=bool)
    draw_items = []
    palette = [
        (255, 65, 54),
        (46, 160, 67),
        (9, 105, 218),
        (191, 135, 0),
        (130, 80, 223),
        (191, 70, 56),
        (31, 136, 168),
        (130, 80, 0),
        (191, 76, 158),
        (87, 96, 106),
    ]

    for score, label, box, mask in zip(scores, labels, boxes, masks):
        if score < cutoff:
            continue
        class_index = int(label) - 1
        if class_index < 0 or class_index >= len(class_names):
            continue
        color = np.asarray(palette[class_index % len(palette)], dtype=np.uint8)
        pixels[mask] = (
            pixels[mask].astype(np.float32) * 0.5
            + color.astype(np.float32) * 0.5
        ).astype(np.uint8)
        combined_mask |= mask
        draw_items.append(
            (float(score), class_names[class_index], box, tuple(color.tolist()))
        )

    result = Image.fromarray(pixels)
    draw = ImageDraw.Draw(result)
    for score, name, box, color in draw_items:
        x0, y0, x1, y1 = [round(float(value)) for value in box]
        draw.rectangle((x0, y0, x1, y1), outline=color, width=3)
        draw.text((x0, max(0, y0 - 16)), f"{name} {score:.2f}", fill=color)
    return result, combined_mask, draw_items


st.title("Environmental Litter Assessment")
st.caption("Research prototype · separate workflows for separate datasets and models")

workflow = st.selectbox("Choose a task workflow", list(WORKFLOWS))
config = WORKFLOWS[workflow]
st.write(f"**Task:** {config['purpose']}")
st.info(config["limitation"])

path = artifact_path(workflow)
if path.is_file():
    st.caption(f"Model artifact: `{path}`")
else:
    st.warning(
        f"No model artifact found at `{path}`. Set `{config['artifact_env']}` to the "
        "local artifact path, or place the artifact at the default path. "
        "Large model files are intentionally not included in this repository."
    )

uploaded_file = st.file_uploader(
    "Upload an image to analyze", type=("jpg", "jpeg", "png", "webp")
)
if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        st.error(f"Could not read the uploaded image: {exc}")
    else:
        st.image(image, caption="Uploaded image", use_container_width=True)
        roi = None
        if workflow == "StreetView-Waste Overflow":
            roi = select_streetview_roi(image)

        if not path.is_file():
            st.info("Add the selected workflow's model file to enable analysis.")
        elif workflow in ("BeachLitter", "StreetView-Waste Overflow") and (
            workflow != "StreetView-Waste Overflow" or roi is not None
        ):
            try:
                model = cached_rtrees_model(
                    str(path), model_modified_time(path)
                )
                threshold = st.slider(
                    "Litter vote threshold",
                    min_value=0.5,
                    max_value=1.0,
                    value=0.95,
                    step=0.05,
                    help=(
                        "0.95 is the validation-selected threshold used for the "
                        "reported results. Other values are exploratory."
                    ),
                )
                image_bgr = cv2.cvtColor(
                    np.asarray(image), cv2.COLOR_RGB2BGR
                )
                target_size = (
                    STREETVIEW_SIZE
                    if workflow == "StreetView-Waste Overflow"
                    else None
                )
                probabilities, predicted_mask = predict_rtrees_mask(
                    model,
                    image_bgr,
                    threshold=threshold,
                    target_size=target_size,
                )
            except (cv2.error, OSError, RuntimeError, ValueError) as exc:
                st.error(f"Could not analyze this image with the selected model: {exc}")
            else:
                coverage_mask = predicted_mask
                roi_mask = None
                if workflow == "StreetView-Waste Overflow":
                    x0, y0, x1, y1 = roi
                    height, width = predicted_mask.shape
                    left, right = round(x0 * width), round(x1 * width)
                    top, bottom = round(y0 * height), round(y1 * height)
                    roi_mask = np.zeros_like(predicted_mask, dtype=bool)
                    roi_mask[top:bottom, left:right] = True
                    coverage_mask = predicted_mask & roi_mask

                st.image(
                    overlay_binary_mask(image, coverage_mask, roi),
                    caption="Model-predicted litter/overflow mask",
                    use_container_width=True,
                )
                denominator = (
                    int(roi_mask.sum()) if roi_mask is not None else coverage_mask.size
                )
                coverage = 100 * int(coverage_mask.sum()) / max(denominator, 1)
                st.metric("Predicted image-space coverage", f"{coverage:.2f}%")
                st.caption(
                    "This is the fraction of the analyzed image or selected ROI "
                    "marked by the model; it is not physical waste area or mass."
                )
        elif workflow == "TACO":
            score_cutoff = st.slider(
                "Detection score cutoff",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05,
                help="This display cutoff is adjustable and is not a new test metric.",
            )
            try:
                model, class_names, device, torch = cached_taco_model(
                    str(path), model_modified_time(path)
                )
                scores, labels, boxes, masks = predict_taco_instances(
                    model, image, device, torch
                )
            except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
                st.error(f"Could not analyze this image with the TACO model: {exc}")
            else:
                result, combined_mask, detections = overlay_taco_instances(
                    image,
                    scores,
                    labels,
                    boxes,
                    masks,
                    class_names,
                    score_cutoff,
                )
                st.image(
                    result,
                    caption="TACO instance-segmentation predictions",
                    use_container_width=True,
                )
                coverage = 100 * float(combined_mask.mean())
                st.metric("Detected instances", len(detections))
                st.metric("Predicted image-space mask coverage", f"{coverage:.2f}%")
                if detections:
                    st.write(
                        "Detected classes: "
                        + ", ".join(
                            f"{name} ({score:.2f})"
                            for score, name, _, _ in detections
                        )
                    )
                else:
                    st.info("No instances met the selected score cutoff.")

        st.caption("Uploaded images are processed in memory and are not saved by this app.")
