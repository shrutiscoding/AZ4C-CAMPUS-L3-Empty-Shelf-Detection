"""Part A: find the packs and the gaps in one shelf photo.

Uses a fine-tuned YOLO11n model exported to ONNX.
Inference runs locally through ONNX Runtime on CPU.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]

IMAGE_SIZE = 640
CONF_THRESHOLD = 0.001
IOU_THRESHOLD = 0.7
MAX_DETECTIONS = 300


def _model_path() -> Path:
    """Find the ONNX weights relative to this source file."""
    return Path(__file__).resolve().parent / "weights" / "best.onnx"


@lru_cache(maxsize=1)
def _get_session() -> ort.InferenceSession:
    """Load the model once and reuse the CPU inference session."""
    model_path = _model_path()

    if not model_path.is_file():
        raise FileNotFoundError(
            f"ONNX model not found: {model_path}. "
            "Place best.onnx inside shelf/weights/."
        )

    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    return session


def _letterbox(image: Image.Image):
    """Resize while preserving aspect ratio and pad to 640x640."""
    original_width, original_height = image.size

    scale = min(
        IMAGE_SIZE / original_width,
        IMAGE_SIZE / original_height,
    )

    new_width = round(original_width * scale)
    new_height = round(original_height * scale)

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR,
    )

    pad_x = (IMAGE_SIZE - new_width) / 2
    pad_y = (IMAGE_SIZE - new_height) / 2

    left = round(pad_x - 0.1)
    top = round(pad_y - 0.1)

    canvas = Image.new(
        "RGB",
        (IMAGE_SIZE, IMAGE_SIZE),
        (114, 114, 114),
    )
    canvas.paste(resized, (left, top))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    array = np.transpose(array, (2, 0, 1))
    array = np.expand_dims(array, axis=0)

    return array, scale, left, top, original_width, original_height


def _nms(boxes: np.ndarray, scores: np.ndarray) -> list[int]:
    """Greedy non-maximum suppression for one class."""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = np.argsort(scores)[::-1]

    keep = []

    while order.size > 0:
        current = int(order[0])
        keep.append(current)

        if len(keep) >= MAX_DETECTIONS or order.size == 1:
            break

        remaining = order[1:]

        xx1 = np.maximum(x1[current], x1[remaining])
        yy1 = np.maximum(y1[current], y1[remaining])
        xx2 = np.minimum(x2[current], x2[remaining])
        yy2 = np.minimum(y2[current], y2[remaining])

        intersection = (
            np.maximum(0, xx2 - xx1)
            * np.maximum(0, yy2 - yy1)
        )

        union = areas[current] + areas[remaining] - intersection
        iou = intersection / np.maximum(union, 1e-7)

        order = remaining[iou <= IOU_THRESHOLD]

    return keep


def detect(image_path: str | Path) -> list[dict]:
    """Detect every pack and gap in one shelf photo.

    Returns dictionaries with:
        label: one of CLASSES
        box: [x1, y1, x2, y2] in original image pixels
        score: confidence between 0 and 1
    """
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    (
        input_tensor,
        scale,
        pad_x,
        pad_y,
        original_width,
        original_height,
    ) = _letterbox(image)

    session = _get_session()
    input_name = session.get_inputs()[0].name

    outputs = session.run(
        None,
        {input_name: input_tensor},
    )

    predictions = np.asarray(outputs[0])

    # Expected YOLO output: (1, 11, 8400).
    predictions = np.squeeze(predictions, axis=0)

    if predictions.shape[0] == 4 + len(CLASSES):
        predictions = predictions.T
    elif predictions.shape[1] != 4 + len(CLASSES):
        raise ValueError(
            f"Unexpected model output shape: {predictions.shape}"
        )

    # YOLO output has center_x, center_y, width, height,
    # followed by the seven class confidence scores.
    boxes_xywh = predictions[:, :4]
    class_scores = predictions[:, 4:]

    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(class_scores)), class_ids]

    valid = scores >= CONF_THRESHOLD
    boxes_xywh = boxes_xywh[valid]
    class_ids = class_ids[valid]
    scores = scores[valid]

    if len(boxes_xywh) == 0:
        return []

    # Convert center-format boxes into corner-format boxes.
    boxes = np.empty_like(boxes_xywh)
    boxes[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
    boxes[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
    boxes[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
    boxes[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

    detections = []

    # Class-wise NMS prevents different product classes from
    # suppressing each other and helps preserve adjacent gaps.
    for class_id in range(len(CLASSES)):
        indices = np.flatnonzero(class_ids == class_id)

        if len(indices) == 0:
            continue

        class_boxes = boxes[indices]
        class_confidences = scores[indices]

        keep = _nms(class_boxes, class_confidences)

        for index in keep:
            x1, y1, x2, y2 = class_boxes[index]

            # Remove letterbox padding and undo resizing.
            x1 = (x1 - pad_x) / scale
            y1 = (y1 - pad_y) / scale
            x2 = (x2 - pad_x) / scale
            y2 = (y2 - pad_y) / scale

            # Clip to original image dimensions.
            x1 = float(np.clip(x1, 0, original_width))
            y1 = float(np.clip(y1, 0, original_height))
            x2 = float(np.clip(x2, 0, original_width))
            y2 = float(np.clip(y2, 0, original_height))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "label": CLASSES[class_id],
                "box": [x1, y1, x2, y2],
                "score": float(class_confidences[index]),
            })

    detections.sort(key=lambda item: item["score"], reverse=True)

    return detections
