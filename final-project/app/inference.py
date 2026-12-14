from pathlib import Path

import cv2
import numpy as np


FEATURE_COUNT = 9  # Lab, HSV, local grayscale mean/std, and gradient magnitude.
VOTE_BATCH_SIZE = 65_536
ROW_BATCH_SIZE = 32
FEATURE_HALO = 4
STREETVIEW_SIZE = (640, 360)


def load_rtrees_model(path):
    try:
        model = cv2.ml.RTrees_load(str(path))
    except cv2.error as exc:
        raise ValueError(f"Could not read the RTrees model file at {path}.") from exc
    if model.empty() or not model.isTrained():
        raise ValueError(f"Could not load a trained RTrees model from {path}.")
    if model.getVarCount() != FEATURE_COUNT:
        raise ValueError(
            f"Expected an RTrees model with {FEATURE_COUNT} features, "
            f"but the artifact uses {model.getVarCount()}."
        )
    return model


def extract_color_texture_features(image_bgr, row_start=0, row_end=None):
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected a non-empty BGR image with three color channels.")

    height = image_bgr.shape[0]
    row_end = height if row_end is None else row_end
    if row_start < 0 or row_end > height or row_start >= row_end:
        raise ValueError("Feature row range must be a non-empty range inside the image.")

    source_start = max(0, row_start - FEATURE_HALO)
    source_end = min(height, row_end + FEATURE_HALO)
    source = image_bgr[source_start:source_end]

    lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(source, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype(np.float32)

    local_mean = cv2.blur(gray, (9, 9))
    local_mean_squared = cv2.blur(gray * gray, (9, 9))
    local_std = np.sqrt(
        np.maximum(local_mean_squared - local_mean * local_mean, 0)
    )
    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient_magnitude = cv2.magnitude(gradient_x, gradient_y)

    features = np.dstack(
        [lab, hsv, local_mean, local_std, gradient_magnitude]
    ).astype(np.float32)
    crop_start = row_start - source_start
    crop_end = crop_start + row_end - row_start
    return np.ascontiguousarray(features[crop_start:crop_end])


def positive_vote_fraction(model, features):
    if features.ndim != 2 or features.shape[1] != FEATURE_COUNT:
        raise ValueError(f"Expected a 2D feature array with {FEATURE_COUNT} columns.")
    if features.dtype != np.float32:
        features = features.astype(np.float32)

    probabilities = np.empty(features.shape[0], dtype=np.float32)
    for start in range(0, features.shape[0], VOTE_BATCH_SIZE):
        batch = np.ascontiguousarray(features[start : start + VOTE_BATCH_SIZE])
        votes = model.getVotes(batch, 0)
        if votes.ndim != 2 or votes.shape[0] != batch.shape[0] + 1:
            raise RuntimeError("Unexpected RTrees vote output shape.")

        class_labels = votes[0].astype(int)
        positive_columns = np.flatnonzero(class_labels == 1)
        if len(positive_columns) != 1:
            raise RuntimeError("Could not identify class 1 in the RTrees vote output.")

        counts = votes[1:].astype(np.float32)
        totals = counts.sum(axis=1)
        probabilities[start : start + len(batch)] = (
            counts[:, positive_columns[0]] / np.maximum(totals, 1)
        )
    return probabilities


def predict_rtrees_mask(model, image_bgr, threshold=0.95, target_size=None):
    if not 0 <= threshold <= 1:
        raise ValueError("The vote threshold must be between 0 and 1.")

    image = image_bgr
    if target_size is not None:
        image = cv2.resize(image_bgr, target_size, interpolation=cv2.INTER_AREA)

    height, width = image.shape[:2]
    probabilities = np.empty((height, width), dtype=np.float32)
    for row_start in range(0, height, ROW_BATCH_SIZE):
        row_end = min(height, row_start + ROW_BATCH_SIZE)
        feature_rows = extract_color_texture_features(image, row_start, row_end)
        probabilities[row_start:row_end] = positive_vote_fraction(
            model, feature_rows.reshape(-1, FEATURE_COUNT)
        ).reshape(row_end - row_start, width)

    return probabilities, probabilities >= threshold


def load_taco_model(path):
    try:
        import torch
        from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    except ImportError as exc:
        raise RuntimeError(
            "TACO inference requires PyTorch and Torchvision. Install compatible "
            "versions using the PyTorch installation selector."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("The TACO checkpoint must be a saved training checkpoint.")
    class_names = checkpoint.get("class_names")
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(class_names, list) or len(class_names) != 10:
        raise ValueError("The TACO checkpoint must contain the 10 trained class names.")
    if not isinstance(state_dict, dict):
        raise ValueError("The TACO checkpoint does not contain model_state_dict.")

    num_classes = len(class_names) + 1
    model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
    box_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(box_features, num_classes)
    mask_features = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        mask_features, 256, num_classes
    )
    model.transform.min_size = (800,)
    model.transform.max_size = 800
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, class_names, device, torch


def predict_taco_instances(model, image, device, torch):
    from torchvision.transforms.functional import to_tensor

    image_tensor = to_tensor(image).to(device)
    with torch.inference_mode():
        prediction = model([image_tensor])[0]

    scores = prediction["scores"].detach().cpu().numpy()
    labels = prediction["labels"].detach().cpu().numpy()
    boxes = prediction["boxes"].detach().cpu().numpy()
    masks = prediction["masks"][:, 0].detach().cpu().numpy() >= 0.5
    return scores, labels, boxes, masks


def filter_taco_instances(scores, labels, boxes, masks, score_threshold):
    if not 0 <= score_threshold <= 1:
        raise ValueError("The score threshold must be between 0 and 1.")

    keep = scores >= score_threshold
    return scores[keep], labels[keep], boxes[keep], masks[keep]


def model_modified_time(path):
    return Path(path).stat().st_mtime_ns
