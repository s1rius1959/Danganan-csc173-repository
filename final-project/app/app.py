"""Environmental Litter and Waste Overflow Assessment - Streamlit app.

Three separate workflows (matching the notebook):
  1. BeachLitter      - OpenCV Random Forest pixel segmentation of artificial litter
  2. StreetView Overflow - OpenCV Random Forest overflow segmentation inside a user ROI
  3. TACO             - Mask R-CNN instance segmentation (10 grouped litter classes)

Run:  streamlit run app.py
Model files go in ./models (or set the paths in the sidebar).
"""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

MODELS_DIR = Path(__file__).parent / "models"
BEACH_MODEL = MODELS_DIR / "beachlitter_random_forest_texture.xml"
OVERFLOW_MODEL = MODELS_DIR / "streetview_waste_overflow_rtrees_expanded.xml"
TACO_MODEL = MODELS_DIR / "augmented_finetune_epoch_1.pth"

TACO_CLASSES = [
    "Plastic packaging and items", "Cigarette", "Bottle",
    "Caps, tabs, and lids", "Cans and metal", "Paper and cardboard",
    "Cups and containers", "Straws and string", "Glass and foam fragments",
    "Other litter",
]

st.set_page_config(page_title="Litter & Waste Overflow Assessment", layout="wide")


# ----------------------------------------------------------------- helpers
def load_image(uploaded):
    data = np.frombuffer(uploaded.getvalue(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        st.error("Could not read that image.")
        st.stop()
    return img


def extract_features(image_bgr):
    """Same 9 features used in the notebook: Lab, HSV, local mean/std, gradient."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (9, 9))
    mean_sq = cv2.blur(gray * gray, (9, 9))
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    return np.dstack([lab, hsv, mean, std, grad]).astype(np.float32)


def positive_vote_fraction(model, features):
    votes = model.getVotes(features, 0)
    labels = votes[0].astype(int)
    cols = np.flatnonzero(labels == 1)
    if len(cols) != 1:
        raise RuntimeError("Could not identify the positive class in model votes.")
    counts = votes[1:].astype(np.float32)
    return counts[:, cols[0]] / np.maximum(counts.sum(axis=1), 1)


@st.cache_resource(show_spinner="Loading Random Forest...")
def load_rtrees(path):
    if not hasattr(cv2, "ml") or not hasattr(cv2.ml, "RTrees_create"):
        raise RuntimeError("OpenCV RTrees missing. Install opencv-contrib-python-headless.")
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise OSError(f"Could not open {path}")
    model = cv2.ml.RTrees_create()
    model.read(storage.getFirstTopLevelNode())
    storage.release()
    if not model.isTrained():
        raise RuntimeError("Model did not load correctly.")
    return model


@st.cache_resource(show_spinner="Loading Mask R-CNN...")
def load_taco(path):
    import torch
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    n = len(TACO_CLASSES) + 1
    model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features, n)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        model.roi_heads.mask_predictor.conv5_mask.in_channels, 256, n)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.transform.min_size = (800,)
    model.transform.max_size = 800
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device).eval(), device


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
    model = load_rtrees(str(model_path))
    h, w = image.shape[:2]
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    feats = extract_features(small)
    frac = positive_vote_fraction(model, feats.reshape(-1, feats.shape[2]))
    mask = (frac.reshape(small.shape[:2]) >= threshold)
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
    st.caption("Random Forest overflow pixels inside a container region of interest. "
               "Pilot test IoU 0.038 / Dice 0.072. The app cannot detect containers, "
               "so choose the ROI yourself.")
    up = st.file_uploader("Upload a street-level image", type=["jpg", "jpeg", "png"], key="o")
    thr = st.slider("Vote threshold", 0.5, 1.0, 0.95, 0.01, key="ot")
    st.markdown("**Container ROI** (fractions of the image; drawn as the green box)")
    c = st.columns(4)
    x1 = c[0].slider("Left", 0.0, 1.0, 0.25, 0.01)
    x2 = c[1].slider("Right", 0.0, 1.0, 0.75, 0.01)
    y1 = c[2].slider("Top", 0.0, 1.0, 0.25, 0.01)
    y2 = c[3].slider("Bottom", 0.0, 1.0, 0.9, 0.01)
    expand = st.slider("Expand ROI by (%)", 0, 100, 50, 5,
                       help="The notebook's selected policy expands container boxes by 50%.")
    if not up:
        return
    if x2 <= x1 or y2 <= y1:
        st.error("ROI right/bottom must exceed left/top.")
        return
    bw, bh = (x2 - x1) * expand / 200, (y2 - y1) * expand / 200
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
    thr = st.slider("Score threshold", 0.05, 0.95, 0.3, 0.05)
    if not up:
        return
    if not TACO_MODEL.exists():
        missing_model(TACO_MODEL)
    import torch
    model, device = load_taco(str(TACO_MODEL))
    img = load_image(up)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    scale = 800 / max(rgb.shape[:2])
    if scale < 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(device)
    with st.spinner("Running Mask R-CNN..."):
        with torch.no_grad():
            pred = model([tensor])[0]
    keep = pred["scores"].cpu().numpy() >= thr
    boxes = pred["boxes"].cpu().numpy()[keep]
    labels = pred["labels"].cpu().numpy()[keep]
    scores = pred["scores"].cpu().numpy()[keep]
    masks = (pred["masks"][:, 0].cpu().numpy() >= 0.5)[keep]

    out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    palette = [tuple(int(v * 255) for v in c[:3][::-1])
               for c in __import__("matplotlib").cm.tab10.colors]
    union = np.zeros(out.shape[:2], bool)
    for b, l, s, m in zip(boxes, labels, scores, masks):
        col = palette[(int(l) - 1) % 10]
        out = overlay_mask(out, m, col, 0.4)
        union |= m
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, f"{TACO_CLASSES[int(l) - 1]} {s:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    c1, c2 = st.columns(2)
    c1.image(rgb, caption="Input", use_container_width=True)
    show_bgr(c2, out, f"{len(scores)} detections (score >= {thr})")
    st.metric("Litter coverage (union of masks)", f"{union.mean() * 100:.2f}%")
    if len(scores):
        st.dataframe(
            {"Class": [TACO_CLASSES[int(l) - 1] for l in labels],
             "Score": [round(float(s), 3) for s in scores],
             "Area (px)": [int(m.sum()) for m in masks]},
            use_container_width=True)


# ------------------------------------------------------------------- main
st.title("Environmental Litter and Waste Overflow Assessment")
choice = st.sidebar.radio("Workflow", ["BeachLitter", "StreetView Overflow", "TACO Litter Detection"])
st.sidebar.markdown("Each workflow uses a separate model trained on a different dataset.")
st.sidebar.info("Results are experimental prototypes and are not reliable enough for "
                "operational waste monitoring.")
{"BeachLitter": page_beach, "StreetView Overflow": page_overflow,
 "TACO Litter Detection": page_taco}[choice]()
