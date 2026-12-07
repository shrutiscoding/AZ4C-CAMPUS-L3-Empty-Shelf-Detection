
from pathlib import Path
from functools import lru_cache

import cv2
import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "hog_svm.joblib"

CLASSES = [
    "Biscuits",
    "Cereal",
    "Juice",
    "Soap",
    "Noodles",
    "Tea",
    "gap",
]

WINDOW_SIZE = (64, 64)

WINDOWS = [
    (48, 56),
    (56, 64),
    (64, 72),
    (72, 80),
]

STRIDE = 16
SCORE_THRESHOLD = 0.001
NMS_THRESHOLD = 0.30
MAX_WINDOWS = 5000


@lru_cache(maxsize=1)
def _load_model():
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def _create_hog():
    return cv2.HOGDescriptor(
        _winSize=(64, 64),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )


def _nms(boxes, scores):
    if not boxes:
        return []

    # OpenCV NMSBoxes expects [x, y, width, height].
    xywh_boxes = [
        [
            int(x1),
            int(y1),
            int(x2 - x1),
            int(y2 - y1),
        ]
        for x1, y1, x2, y2 in boxes
    ]

    indices = cv2.dnn.NMSBoxes(
        xywh_boxes,
        scores,
        SCORE_THRESHOLD,
        NMS_THRESHOLD,
    )

    if len(indices) == 0:
        return []

    return np.asarray(indices).reshape(-1).tolist()


def detect(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    height, width = image.shape[:2]

    saved = _load_model()
    model = saved["model"]
    hog = _create_hog()

    features = []
    boxes = []

    # Generate sliding windows at multiple scales.
    for win_w, win_h in WINDOWS:
        for y in range(0, height - win_h + 1, STRIDE):
            for x in range(0, width - win_w + 1, STRIDE):

                crop = image[y:y + win_h, x:x + win_w]
                resized = cv2.resize(crop, WINDOW_SIZE)

                feature = hog.compute(resized).flatten()

                features.append(feature)
                boxes.append([
                    x,
                    y,
                    x + win_w,
                    y + win_h,
                ])

                if len(features) >= MAX_WINDOWS:
                    break

            if len(features) >= MAX_WINDOWS:
                break

        if len(features) >= MAX_WINDOWS:
            break

    if not features:
        return []

    X = np.asarray(features, dtype=np.float32)

    predictions = model.predict(X)
    margins = model.decision_function(X)

    # Convert SVM margins into ranking scores.
    margins = margins - np.max(margins, axis=1, keepdims=True)
    probabilities = np.exp(margins)
    probabilities /= np.sum(probabilities, axis=1, keepdims=True)

    # IMPORTANT: SVM output columns follow model.classes_.
    model_classes = list(model.classes_)

    results = []

    # Perform NMS separately for each class.
    for class_name in CLASSES:

        if class_name not in model_classes:
            continue

        class_col = model_classes.index(class_name)

        class_indices = [
            i
            for i, predicted_label in enumerate(predictions)
            if (
                predicted_label == class_name
                and probabilities[i, class_col] >= SCORE_THRESHOLD
            )
        ]

        if not class_indices:
            continue

        class_boxes = [
            boxes[i]
            for i in class_indices
        ]

        class_scores = [
            float(probabilities[i, class_col])
            for i in class_indices
        ]

        keep = _nms(class_boxes, class_scores)

        for index in keep:
            results.append({
                "label": class_name,
                "box": [
                    float(v)
                    for v in class_boxes[index]
                ],
                "score": class_scores[index],
            })

    results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return results
