"""Environmental Litter and Waste Overflow Assessment - Streamlit app.

Three separate workflows (matching the notebook):
  1. BeachLitter      - OpenCV Random Forest pixel segmentation of artificial litter
  2. StreetView Overflow - OpenCV Random Forest overflow segmentation inside a user ROI
  3. TACO             - Mask R-CNN instance segmentation (10 grouped litter classes)

Run:  streamlit run app/app.py
Model files go in ./models (or set the paths in the sidebar).
"""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from inference import (
    STREETVIEW_SIZE,
    filter_taco_instances,
    load_rtrees_model,
    load_taco_model,
    model_modified_time,
    predict_rtrees_mask,
    predict_taco_instances,
)

MODELS_DIR = Path(__file__).parent / "models"
BEACH_MODEL = MODELS_DIR / "beachlitter_random_forest_texture.xml"
OVERFLOW_MODEL = MODELS_DIR / "streetview_waste_overflow_rtrees_expanded.xml"
TACO_MODEL = MODELS_DIR / "augmented_finetune_epoch_1.pth"

st.set_page_config(page_title="Litter & Waste Overflow Assessment", layout="wide")


# ----------------------------------------------------------------- helpers
def load_image(uploaded):
    data = np.frombuffer(uploaded.getvalue(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        st.error("Could not read that image.")
        st.stop()
    return img


@st.cache_resource(show_spinner="Loading Random Forest...")
def load_rtrees(path, modified_time):
    return load_rtrees_model(path)


@st.cache_resource(show_spinner="Loading Mask R-CNN...")
def load_taco(path, modified_time):
    return load_taco_model(path)


def overlay_mask(image_bgr, mask, color=(0, 0, 255), alpha=0.5):
    out = image_bgr.copy()
    colored = np.zeros_like(out)
    colored[:] = color
    blended = cv2.addWeighted(out, 1 - alpha, colored, alpha, 0)
    out[mask] = blended[mask]
    return out


def show_bgr(col, img, caption):
    col.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=caption, use_container_width=True)


def missing_model(path):
    st.warning(
        f"Model file not found: `{path}`\n\nCopy it from your Google Drive "
        "`CSC173_Final_Project/outputs/` folder into the `models/` directory."
    )
    st.stop()


# ------------------------------------------------------------- workflows
def segment_rf(image, model_path, size, threshold, roi=None):
    if not Path(model_path).exists():
        missing_model(model_path)
    model = load_rtrees(str(model_path), model_modified_time(model_path))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    frac, mask = predict_rtrees_mask(model, small, threshold=threshold)
    if roi is not None:
        x1, y1, x2, y2 = roi
        roi_mask = np.zeros_like(mask)
        roi_mask[int(y1 * size[1]):int(y2 * size[1]), int(x1 * size[0]):int(x2 * size[0])] = True
        mask &= roi_mask
    else:
        roi_mask = np.ones_like(mask)
    return small, mask, roi_mask, frac.reshape(small.shape[:2])


def page_beach():
    st.subheader("BeachLitter - artificial litter segmentation")
    st.caption("Random Forest on colour + texture features. Prototype; test IoU 0.042, "
               "Dice 0.081 at threshold 0.95 - expect many false positives/negatives.")
    up = st.file_uploader("Upload a beach / outdoor image", type=["jpg", "jpeg", "png"], key="b")
    thr = st.slider("Vote threshold", 0.5, 1.0, 0.95, 0.01, key="bt")
    width = st.select_slider("Processing width (px)", [320, 480, 640, 800], 480)
    if not up:
        return
    img = load_image(up)
    h, w = img.shape[:2]
    size = (width, max(1, round(h * width / w)))
    small, mask, _, frac = segment_rf(img, BEACH_MODEL, size, thr)
    c1, c2, c3 = st.columns(3)
    show_bgr(c1, small, "Input")
    show_bgr(c2, overlay_mask(small, mask), "Predicted litter")
    c3.image((mask * 255).astype(np.uint8), caption="Mask", use_container_width=True)
    st.metric("Estimated litter coverage (image space)", f"{mask.mean() * 100:.2f}%")


def page_overflow():
    st.subheader("StreetView-Waste - overflow assessment")
    st.caption(
        "Expanded-model test IoU 0.0338 / Dice 0.0654 at threshold 0.95; "
        "the original pilot scored IoU 0.0375 / Dice 0.0723. The models are "
        "distinct. Test metrics used ground-truth container boxes, not this "
        "user-selected ROI, so they are not directly comparable."
    )
    up = st.file_uploader("Upload a street-level image", type=["jpg", "jpeg", "png"], key="o")
    thr = st.slider("Vote threshold", 0.5, 1.0, 0.95, 0.01, key="ot")
    st.markdown("**Container ROI** (fractions of the image; drawn as the green box)")
    c = st.columns(4)
    x1 = c[0].slider("Left", 0.0, 1.0, 0.25, 0.01)
    x2 = c[1].slider("Right", 0.0, 1.0, 0.75, 0.01)
    y1 = c[2].slider("Top", 0.0, 1.0, 0.25, 0.01)
    y2 = c[3].slider("Bottom", 0.0, 1.0, 0.9, 0.01)
    expand = st.slider(
        "Expand ROI by (%)",
        0,
        100,
        50,
        5,
        help="Expansion is applied on each side; the test policy used 50% per side.",
    )
    if not up:
        return
    if x2 <= x1 or y2 <= y1:
        st.error("ROI right/bottom must exceed left/top.")
        return
    bw, bh = (x2 - x1) * expand / 100, (y2 - y1) * expand / 100
    roi = (max(0, x1 - bw), max(0, y1 - bh), min(1, x2 + bw), min(1, y2 + bh))
    img = load_image(up)
    small, mask, roi_mask, _ = segment_rf(img, OVERFLOW_MODEL, (640, 360), thr, roi)
    boxed = small.copy()
    H, W = small.shape[:2]
    cv2.rectangle(boxed, (int(x1 * W), int(y1 * H)), (int(x2 * W), int(y2 * H)), (0, 255, 0), 2)
    cv2.rectangle(boxed, (int(roi[0] * W), int(roi[1] * H)), (int(roi[2] * W), int(roi[3] * H)),
                  (255, 200, 0), 1)
    c1, c2 = st.columns(2)
    show_bgr(c1, boxed, "Input with container (green) and expanded ROI (blue)")
    show_bgr(c2, overlay_mask(small, mask, (0, 128, 255)), "Predicted overflow")
    ratio = mask.sum() / max(roi_mask.sum(), 1) * 100
    st.metric("Overflow pixels within ROI", f"{ratio:.2f}%")


def page_taco():
    st.subheader("TACO - litter instance segmentation")
    st.caption("Mask R-CNN ResNet-50 FPN v2, 10 grouped classes. Test box AP 13.1%, "
               "mask AP 12.0% - modest prototype.")
    up = st.file_uploader("Upload a litter image", type=["jpg", "jpeg", "png"], key="t")
    thr = st.slider(
        "Score threshold",
        0.05,
        0.95,
        0.3,
        0.05,
        help="Only detections at or above this confidence score are shown.",
    )
    if not up:
        return
    if not TACO_MODEL.exists():
        missing_model(TACO_MODEL)
    model, class_names, device, torch = load_taco(
        str(TACO_MODEL), model_modified_time(TACO_MODEL)
    )
    img = load_image(up)
    rgb_image = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    with st.spinner("Running Mask R-CNN..."):
        scores, labels, boxes, masks = predict_taco_instances(
            model, rgb_image, device, torch
        )
    scores, labels, boxes, masks = filter_taco_instances(
        scores, labels, boxes, masks, thr
    )
    rgb = np.asarray(rgb_image)
    out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    palette = [
        (54, 65, 255), (67, 160, 46), (218, 105, 9), (0, 135, 191),
        (223, 80, 130), (56, 70, 191), (168, 136, 31), (0, 80, 130),
        (158, 76, 191), (106, 96, 87),
    ]
    union = np.zeros(out.shape[:2], bool)
    for b, l, s, m in zip(boxes, labels, scores, masks):
        col = palette[(int(l) - 1) % 10]
        out = overlay_mask(out, m, col, 0.4)
        union |= m
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, f"{class_names[int(l) - 1]} {s:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    c1, c2 = st.columns(2)
    c1.image(rgb, caption="Input", use_container_width=True)
    show_bgr(c2, out, f"{len(scores)} detections (score >= {thr})")
    st.metric("Litter coverage (union of masks)", f"{union.mean() * 100:.2f}%")
    if len(scores):
        st.dataframe(
            {"Class": [class_names[int(l) - 1] for l in labels],
             "Score": [round(float(s), 3) for s in scores],
             "Area (px)": [int(m.sum()) for m in masks]},
            use_container_width=True)
    else:
        st.info("No instances met the selected score threshold.")


# ------------------------------------------------------------------- main
st.title("Environmental Litter and Waste Overflow Assessment")
choice = st.sidebar.radio("Workflow", ["BeachLitter", "StreetView Overflow", "TACO Litter Detection"])
st.sidebar.markdown("Each workflow uses a separate model trained on a different dataset.")
st.sidebar.info("Results are experimental prototypes and are not reliable enough for "
                "operational waste monitoring.")
{"BeachLitter": page_beach, "StreetView Overflow": page_overflow,
 "TACO Litter Detection": page_taco}[choice]()
