# AZ4C Campus Challenge – Level 3: Empty Shelf Detection for Nimbus Mart

An offline computer vision and retail restocking pipeline that detects product packs and empty shelf gaps in supermarket bay photos and translates those gaps into actionable, planogram-guided restocking instructions.

## Problem Statement

Nimbus Mart is a fictional supermarket chain facing lost sales when shelves go empty between twice-daily manual aisle checks. Fixed cameras mounted in front of shelf bays capture `640x480` RGB images containing 3 or 4 shelves and up to 6 fictional product brands:

- **Biscuits** (`KRUMBLO`)
- **Cereal** (`OATORA`)
- **Juice** (`FRUZZ`)
- **Soap** (`MOONDEW`)
- **Noodles** (`ZOOMZ`)
- **Tea** (`TEALUME`)
- **gap** (one empty product facing where a pack should stand)

Camera images include realistic visual challenges such as overall brightness shifts, left-to-right lighting gradients, cast shadows, price tags occluding the bottom of packs, Gaussian blur, sensor noise, and JPEG compression artifacts.

## Business Objective

Automate empty-shelf monitoring from bay photographs by:

1. Detecting all visible product packs and empty shelf gaps (`shelf.detector.detect()`).
2. Mapping confident gap detections (`score >= 0.5`) to physical aisle, bay, shelf, and product-section coordinates using the store planogram (`shelf.restock.restock()`).
3. Producing concise, ordered restocking instructions for store associates, such as:

```text
Aisle 1, bay 1, shelf 1: 2 gaps, restock Biscuits
```

## Main Features

- **Offline CPU Object Detection (`shelf/detector.py`):** Runs a fine-tuned **YOLO11n** model exported to ONNX (`shelf/weights/best.onnx`, ~10.1 MB) using `onnxruntime` on CPU—no GPU, PyTorch, or internet access needed at inference time.
- **Aspect-Ratio Preserving Preprocessing & Class-Wise NMS:** Letterboxes input photos to `640x640`, filters candidate predictions, applies per-class greedy non-maximum suppression (NMS), and maps bounding boxes back to original image pixel coordinates.
- **Planogram-Based Restock Generator (`shelf/restock.py`):** Matches detected gap centers against half-open shelf `[y1, y2)` and section `[x1, x2)` intervals, generating human-readable restock lines in planogram order.
- **Classical CV Research Baseline (`model1/`):** Preserves the **HOG + Linear SVM** sliding-window detector (`model1/detector.py`, `model1/hog_svm.joblib`) used during model comparison.
- **Deterministic Synthetic Dataset Generator (`data/generate.py`):** Generates 300 reproducible labeled shelf photos, YOLO annotations, `labels.json`, `planogram.json`, `restock.txt`, and train/val split files seeded by student email.
- **Automated Test Suite (`tests/`):** 11 `pytest` unit and integration tests covering `detect()` output contracts, per-shelf gap counting, confidence thresholds, half-open boundary handling, ordering, and ground-truth `restock.txt` verification.

## Project Architecture and Folder Structure

```text
AZ4C-CAMPUS-L3-shelf-starter/
├── shelf/
│   ├── __init__.py          # Exports CLASSES, detect, and restock
│   ├── detector.py          # Final YOLO11n ONNX CPU detector (Part A)
│   ├── restock.py           # Planogram restock list generator (Part B)
│   └── weights/
│       └── best.onnx        # Fine-tuned YOLO11n weights exported to ONNX (~10.1 MB)
├── model1/
│   ├── detector.py          # Classical HOG + Linear SVM baseline detector
│   └── hog_svm.joblib       # Trained Linear SVM baseline artifact (~153 KB)
├── data/
│   ├── generate.py          # Deterministic synthetic dataset generator (300 images)
│   └── shelves/             # Generated locally via generate.py (ignored by Git)
├── tests/
│   ├── test_sample.py       # Starter format, restock, and gap-count tests (3 tests)
│   └── test_restock.py      # Custom unit & integration tests for restock() (8 tests)
├── conftest.py              # Ensures repository root is on sys.path for pytest
├── model_comparison.json    # Saved validation metrics summary for both approaches
├── requirements.txt         # Runtime and test dependencies
├── README.md                # Project documentation
├── RESEARCH.md              # One-page research note comparing Model 1 and Model 2
└── .gitignore               # Excludes .venv/, data/shelves/, caches, and checkpoints
```

## Technologies and Libraries Used

### Runtime & Testing (`requirements.txt`)
- **Python 3.10+** (verified on Python 3.11.3)
- **onnxruntime** — CPU inference engine for `shelf/weights/best.onnx`
- **numpy** — Tensor normalization, vectorized box conversion, and greedy NMS
- **Pillow** — Image loading, RGB conversion, and bilinear letterboxing
- **pytest** — Unit and integration test runner

### Model Training & Optional Research Baseline (Not Required for Final Inference)
- **Ultralytics YOLO11n** (trained in Google Colab on NVIDIA Tesla T4 GPU and exported to ONNX)
- **OpenCV (`cv2`), `joblib`, `scikit-learn`** (used only by the optional `model1/detector.py` HOG + Linear SVM baseline)

## Two Detection Approaches Compared

### Model 1: HOG + Linear SVM (Classical CV Baseline — `model1/`)
- Uses OpenCV `HOGDescriptor` (`64x64` window, `16x16` block, `8x8` block stride, `8x8` cell, 9 orientation bins → **1,764 features**) combined with a **Linear SVM** trained on **8,300** cropped samples.
- Evaluates multi-scale sliding windows (`48x56`, `56x64`, `64x72`, `72x80` at stride `16`, capped at `5,000` windows), converts SVM decision margins via softmax, and applies OpenCV `cv2.dnn.NMSBoxes` (`SCORE_THRESHOLD = 0.001`, `NMS_THRESHOLD = 0.30`).
- Retained in `model1/` as a benchmark showing why hand-crafted edge histograms struggle on low-contrast empty shelf gaps and synthetic lighting/blur variations.

### Model 2: YOLO11n Exported to ONNX (Final Selected Model — `shelf/`)
- Fine-tunes pretrained **YOLO11n** on **250** training images (`train.txt`) and validates on **50** held-out images (`val.txt`) for **50 epochs** on an NVIDIA Tesla T4 GPU in Google Colab (~3.54 minutes).
- Exported to ONNX (`shelf/weights/best.onnx`) so `shelf/detector.py` executes end-to-end detection purely on CPU without PyTorch or Ultralytics installed locally.

For full quantitative comparisons and methodology details, see [RESEARCH.md](RESEARCH.md).

## Final Detection Pipeline (`shelf/detector.py`)

`detect(image_path: str | Path) -> list[dict]` processes each shelf photo through five stages:

1. **Image Preprocessing & Letterboxing (`_letterbox`):**
   - Opens the image with `Pillow` and converts it to `RGB`.
   - Computes `scale = min(640 / original_width, 640 / original_height)` and resizes with `Image.Resampling.BILINEAR`.
   - Pads onto a `640x640` canvas filled with `(114, 114, 114)` using `left = round(pad_x - 0.1)` and `top = round(pad_y - 0.1)`.
   - Scales pixel values to `[0.0, 1.0]` (`float32`), transposes from `HWC` to `CHW`, and adds a batch dimension `(1, 3, 640, 640)`.
2. **ONNX Runtime CPU Inference (`_get_session`):**
   - Loads `shelf/weights/best.onnx` once (cached via `@lru_cache(maxsize=1)`) using `providers=["CPUExecutionProvider"]`.
   - Runs inference on input tensor `images` (`[1, 3, 640, 640]`), producing `output0` with shape `(1, 11, 8400)` (4 box coordinates `cx, cy, w, h` + 7 class scores across 8,400 anchors), squeezed and transposed to `(8400, 11)`.
3. **Confidence Filtering:**
   - Selects the highest-scoring class per anchor (`argmax`) and keeps predictions with `score >= CONF_THRESHOLD` (`0.001`). Retaining low-confidence candidates lets downstream evaluators compute full precision-recall curves for `mAP@0.5`, while `restock()` filters gaps at `score >= 0.5`.
4. **Bounding Box Processing & Class-Wise NMS (`_nms`):**
   - Converts `[cx, cy, w, h]` into corner coordinates `[x1, y1, x2, y2]`.
   - Applies greedy NMS independently per class (`IOU_THRESHOLD = 0.7`, `MAX_DETECTIONS = 300` per class) so different product classes and adjacent gaps do not suppress one another.
   - Maps boxes back to original pixel coordinates via `(coord - pad) / scale`, clips to `[0, original_width]` and `[0, original_height]`, and discards degenerate boxes (`x2 <= x1` or `y2 <= y1`).
5. **Detection Output Format:**
   - Returns a list of dictionaries sorted by `score` descending:
     ```python
     {"label": str, "box": [x1, y1, x2, y2], "score": float}
     ```
     where `label` is in `CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]`, `box` is in original image pixels, and `score` is in `[0.0, 1.0]`.

## How `restock()` Works (`shelf/restock.py`)

`restock(detections_by_image: dict[str, list[dict]], planogram: dict[str, dict]) -> list[str]` converts raw detections and planogram metadata into restocking lines:

1. Iterates through `planogram` in its dictionary key order (`image_name`, `plan`).
2. Filters `detections_by_image.get(image_name, [])` to keep only detections where `label == "gap"` and `score >= 0.5` (if `score` is omitted from ground-truth boxes, it defaults to `1.0`).
3. Computes the center `(cx, cy) = ((x1 + x2) / 2, (y1 + y2) / 2)` of each qualifying gap box.
4. Sorts shelves top-to-bottom by `(y1, shelf)` and selects gaps whose center `cy` falls inside `[y1, y2)` (`y1 <= cy < y2`).
5. Within each shelf, sorts sections left-to-right by `x1` and counts gaps whose center `cx` falls inside `[x1, x2)` (`x1 <= cx < x2`).
6. Emits one formatted line for every section with `count >= 1` (using singular `"gap"` when `count == 1`, otherwise `"gaps"`):
   ```text
   {location}, shelf {shelf}: {count} {gap|gaps}, restock {product}
   ```

## Windows Installation & Setup

Open PowerShell in the project root directory:

### 1. Create and Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If PowerShell blocks script execution, allow local activation scripts for the current user once:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

### 2. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` installs `numpy`, `Pillow`, `onnxruntime`, and `pytest`.

*(Optional — only needed if running the classical `model1/detector.py` baseline separately:)*
```powershell
pip install opencv-python joblib scikit-learn
```

## Dataset Generation

Generate your deterministic 300-image synthetic shelf dataset using your assignment invitation email:

```powershell
python data/generate.py --me your.email@example.com
```

`data/generate.py` hashes your lowercased email with SHA-256 (`seed_of()`) so the exact same images and annotations can be regenerated reproducibly. It writes the following files into `data/shelves/` (about 30 MB, excluded from Git by `.gitignore`):

| File | Description |
| --- | --- |
| `images/shelf_0001.jpg` … `shelf_0300.jpg` | 300 synthetic `640x480` RGB shelf bay images |
| `labels/shelf_0001.txt` … `shelf_0300.txt` | Normalized YOLO labels (`class_id cx cy w h`) |
| `labels.json` | Pixel-coordinate ground-truth boxes per image |
| `planogram.json` | Location string, shelf `[y1, y2)`, and section `[x1, x2)` product map per image |
| `restock.txt` | Ground-truth restock instructions computed from true boxes |
| `train.txt` / `val.txt` | Ultralytics split files (first 250 images train, last 50 validation) |
| `data.yaml` | Ultralytics dataset configuration pointing to `data/shelves` |

> Do not edit generated files inside `data/shelves/` and do not commit `data/shelves/` to Git.

## Running the Tests

Run the full test suite from the repository root with the virtual environment active:

```powershell
pytest -q
```

Or explicitly via the virtual environment Python:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

**Test coverage (11 tests total):**
- `tests/test_sample.py` (3 tests): `restock()` counts/ordering check, `detect()` output dictionary format validation, and per-shelf gap-count accuracy (`>= 80%`) on the first 10 generated photos.
- `tests/test_restock.py` (8 tests): confidence threshold boundary (`0.49` vs `0.50`), missing-score fallback (`1.0`), multiple gaps in one section, left-to-right section sorting, top-to-bottom shelf & planogram image ordering, empty/missing inputs, half-open interval boundaries `[x1, x2)` and `[y1, y2)`, and exact match against `data/shelves/restock.txt`.

*(Note: 3 dataset-dependent tests skip automatically with a prompt to run `data/generate.py` if `data/shelves/labels.json` is not present.)*

## Usage Examples (`detect()` and `restock()`)

```python
import json
from pathlib import Path
from shelf import detect, restock

# 1. Run detection on a single shelf photo
image_path = Path("data/shelves/images/shelf_0001.jpg")
detections = detect(image_path)

print(f"Total detections returned: {len(detections)}")
print("Top detection:", detections[0])

# 2. Generate restock instructions using the planogram
planogram = json.loads(Path("data/shelves/planogram.json").read_text())
sample_plan = {"shelf_0001.jpg": planogram["shelf_0001.jpg"]}
lines = restock({"shelf_0001.jpg": detections}, sample_plan)

for line in lines:
    print(line)
```

Example output observed on a generated `shelf_0001.jpg`:

```text
Total detections returned: 47
Top detection: {'label': 'Cereal', 'box': [192.16476440429688, 68.90087890625, 246.05252075195312, 153.07708740234375], 'score': 0.9809263944625854}
Aisle 1, bay 1, shelf 1: 1 gap, restock Cereal
Aisle 1, bay 1, shelf 1: 2 gaps, restock Biscuits
Aisle 1, bay 1, shelf 2: 2 gaps, restock Soap
Aisle 1, bay 1, shelf 2: 1 gap, restock Biscuits
Aisle 1, bay 1, shelf 3: 3 gaps, restock Tea
```

## Model File Location and Inference Requirements

- **Weights path:** `shelf/weights/best.onnx` (`10,629,650` bytes ≈ `10.1 MB`, well below the 50 MB repository limit).
- **Resolution:** Resolved relative to `shelf/detector.py` via `Path(__file__).resolve().parent / "weights" / "best.onnx"`, so `detect()` works regardless of the current working directory.
- **Inference requirements:** Runs completely offline on CPU using `onnxruntime`'s `CPUExecutionProvider`, `numpy`, and `Pillow`. At ~`0.1147` seconds per image on CPU, 50 evaluation photos finish in a few seconds (well within the 30-minute limit).

## Evaluation Results (Synthetic Validation Split)

The table below summarizes validation metrics measured on the **50 held-out synthetic images** (`val.txt`, 179 shelves, 265 ground-truth gaps, evaluated at IoU threshold `0.5` and confidence threshold `0.5`):

| Model | mAP@0.5 | Precision (@0.5) | Recall (@0.5) | Exact Shelf Gap Accuracy | Gap-Count MAE | CPU Time / Image |
| --- | --- | --- | --- | --- | --- | --- |
| **Model 1: HOG + Linear SVM** | 5.64% | 19.07% | 10.27% | 22.35% (40/179) | 1.480 | 0.5240 s |
| **Model 2: YOLO11n (ONNX)** | **99.37%** | **99.23%** | **98.97%** | **95.53% (171/179)** | **0.050** | **0.1147 s** |

> **Important:** These metrics come exclusively from the **50-image synthetic validation dataset** generated by `data/generate.py`. They do not demonstrate equivalent performance on real-world supermarket photographs or on the hidden evaluation set.

## Limitations and Possible Future Improvements

- **Synthetic-to-Real Domain Gap:** `data/generate.py` renders flat 2D pack graphics with distinct non-overlapping background colors, fixed canonical dimensions, and orthogonal shelf boards. Real supermarket bays introduce 3D perspective, camera tilt, shelf-edge reflections, hand/cart occlusions, and products pushed back on the shelf.
- **Fixed Planogram Coordinates:** `restock()` relies on static pixel boundaries (`y1`, `y2`, `x1`, `x2`). Camera movement in a physical aisle would shift coordinates unless preceded by shelf-line calibration or homography alignment.
- **Multi-Facing Merged Gaps:** Real empty spaces spanning two or three adjacent facings often look like one wide continuous void rather than separate single-pack `gap` boxes; width-based facing estimation against the planogram would improve multi-gap counting in production.
- **Low Internal Confidence Floor in `detect()`:** `detect()` uses `CONF_THRESHOLD = 0.001` so evaluation scripts can sweep confidence thresholds for `mAP@0.5`. Callers consuming `detect()` directly for visualization should filter by `score >= 0.5` (as `restock()` already does).
- **Future Improvements:** Fine-tune on real annotated Nimbus Mart shelf photographs, add perspective-correction preprocessing, and benchmark INT8 ONNX quantization if deploying onto edge store cameras.

## Licensing and Third-Party Dependencies

| Component | License | Commercial / Assignment Notes |
| --- | --- | --- |
| **Ultralytics YOLO11n** (`best.onnx` architecture/weights) | **AGPL-3.0** | Permitted for this campus assignment. Commercial deployment at Nimbus Mart requires either an Ultralytics commercial license, releasing the application under AGPL-3.0, or retraining a permissively licensed detector (e.g., torchvision Faster R-CNN). |
| **ONNX Runtime** | **MIT** | Permissive open-source license. |
| **NumPy** | **BSD-3-Clause** | Permissive open-source license. |
| **Pillow** | **HPND / MIT-CMU** | Permissive open-source license. |
| **pytest** | **MIT** | Permissive open-source license. |
| **OpenCV / scikit-learn / joblib** *(optional `model1/` baseline)* | **Apache-2.0 / BSD-3-Clause** | Permissive open-source licenses. |

## AI Tools Used

ChatGPT and Antigravity were used during this project for development assistance, debugging, documentation, and project review. All code, model outputs, and test results were verified locally against the project test suite.

## Conclusion

This project delivers a tested, self-contained, CPU-ready empty-shelf detection and restocking system for Nimbus Mart. By pairing a fine-tuned **YOLO11n** model exported to **ONNX** (`99.37% mAP@0.5` and `95.53%` exact shelf gap accuracy on the synthetic validation split) with deterministic planogram mapping in `restock()`, the solution runs reliably offline in Python without GPU hardware while keeping the classical HOG + Linear SVM baseline documented in `model1/` and `RESEARCH.md`.
