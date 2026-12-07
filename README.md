# AZ4C Campus Challenge – Level 3: Empty Shelf Detection

An offline computer vision and retail restocking pipeline for Nimbus Mart that detects product packs and empty shelf gaps in supermarket bay photographs, then converts those detections into actionable, planogram-guided restocking instructions.

## 1. Problem Statement

Nimbus Mart is a fictional supermarket chain facing lost sales when shelves become empty between twice-daily manual aisle checks.

Fixed cameras capture 640 × 480 RGB images containing 3 or 4 shelves and up to 6 fictional product brands:

| Class | Product Brand |
|---|---|
| Biscuits | KRUMBLO |
| Cereal | OATORA |
| Juice | FRUZZ |
| Soap | MOONDEW |
| Noodles | ZOOMZ |
| Tea | TEALUME |
| gap | One empty product facing |

The generated camera images include realistic visual challenges such as:

- Overall brightness variations.
- Left-to-right lighting gradients.
- Cast shadows.
- Price-tag occlusion near the bottom of packs.
- Gaussian blur.
- Sensor noise.
- JPEG compression artifacts.

## 2. Business Objective

The objective is to automate empty-shelf monitoring using supermarket bay photographs.

The system performs three main tasks:

1. Detects visible product packs and empty shelf gaps using `shelf.detector.detect()`.
2. Maps confident gap detections (score ≥ 0.5) to aisle, bay, shelf, and product-section coordinates using the store planogram.
3. Produces concise, ordered restocking instructions for store associates.

Example:

```text
Aisle 1, bay 1, shelf 1: 2 gaps, restock Biscuits
```

## 3. Main Features

- **Offline CPU Object Detection:** Uses a fine-tuned YOLO11n model exported to ONNX and runs through ONNX Runtime.
- **Aspect-Ratio-Preserving Preprocessing:** Resizes and letterboxes images to 640 × 640 without distorting the original image.
- **Class-Wise Non-Maximum Suppression:** Removes duplicate detections independently for each object class.
- **Planogram-Based Restocking:** Maps detected gap centers to shelf and product-section intervals.
- **Classical CV Research Baseline:** Retains the HOG + Linear SVM detector for comparison.
- **Deterministic Dataset Generator:** Generates 300 reproducible labeled shelf images and annotations using the student's assignment email.
- **Automated Test Suite:** Includes 11 unit and integration tests covering detection output and restocking behavior.
- **Annotated Image Output:** Saves a visual result with red boxes for empty gaps and green boxes for detected products.

## 4. Project Architecture and Folder Structure

```text
AZ4C-CAMPUS-L3-shelf-starter/
│
├── shelf/
│   ├── __init__.py
│   ├── detector.py
│   ├── restock.py
│   └── weights/
│       └── best.onnx
│
├── model1/
│   ├── detector.py
│   └── hog_svm.joblib
│
├── data/
│   ├── generate.py
│   └── shelves/                 # Generated locally
│
├── tests/
│   ├── test_sample.py
│   └── test_restock.py
│
├── demo_output/
│   └── shelf_0001_detected.jpg  # Generated demo image
│
├── conftest.py
├── model_comparison.json
├── requirements.txt
├── README.md
├── RESEARCH.md
└── .gitignore
```

**Main files:**

| File | Purpose |
|---|---|
| `shelf/detector.py` | Final YOLO11n ONNX CPU detector |
| `shelf/restock.py` | Planogram-based restocking instructions |
| `shelf/weights/best.onnx` | Trained object detection model |
| `model1/detector.py` | Classical HOG + Linear SVM baseline |
| `model1/hog_svm.joblib` | Trained SVM artifact |
| `data/generate.py` | Personalized synthetic dataset generator |
| `model_comparison.json` | Saved model validation metrics |
| `RESEARCH.md` | Research and model comparison report |

## 5. Technologies and Libraries Used

### Runtime and Testing

- Python 3.10+ (verified with Python 3.11.3).
- ONNX Runtime – CPU model inference.
- NumPy – Tensor normalization and bounding-box calculations.
- Pillow – Image loading, RGB conversion, resizing, and preprocessing.
- pytest – Unit and integration testing.

### Model Training and Research Baseline

- Ultralytics YOLO11n – Model training and ONNX export.
- Google Colab with NVIDIA Tesla T4 GPU – Model training.
- OpenCV – HOG feature extraction and classical computer vision.
- joblib – Saving the trained SVM model.
- scikit-learn – Linear SVM classifier.

The final inference pipeline does not require PyTorch, Ultralytics, OpenCV, or GPU hardware.

## 6. Two Detection Approaches Compared

### Model 1: HOG + Linear SVM (Classical CV Baseline)

The first approach uses Histogram of Oriented Gradients (HOG) features combined with a Linear Support Vector Machine.

Implementation details:

- OpenCV HOGDescriptor with a 64 × 64 window.
- 16 × 16 block size.
- 8 × 8 block stride.
- 8 × 8 cell size.
- 9 orientation bins.
- 1,764 HOG features.
- Linear SVM trained on 8,300 cropped samples.
- Multi-scale sliding-window detection at different window sizes.
- OpenCV non-maximum suppression to remove overlapping detections.

This model is retained in `model1/` as a research baseline. It demonstrates the limitations of hand-crafted edge features when detecting low-contrast empty shelf gaps under different lighting and blur conditions.

### Model 2: YOLO11n + ONNX (Final Selected Model)

The final approach uses a fine-tuned YOLO11n object detection model.

Training details:

- 250 training images.
- 50 held-out validation images.
- 50 training epochs.
- NVIDIA Tesla T4 GPU through Google Colab.
- Approximately 3.54 minutes of training time.
- Exported to ONNX format for offline CPU inference.

The trained model is stored at:

```text
shelf/weights/best.onnx
```

The ONNX model is approximately 10.1 MB and runs locally using ONNX Runtime without requiring a GPU.

## 7. Final Detection Pipeline – shelf/detector.py

The main detection function is:

```python
detect(image_path: str | Path) -> list[dict]
```

It processes each shelf photograph through the following stages.

### Step 1: Image Preprocessing

- Opens the image using Pillow.
- Converts it to RGB.
- Calculates a scale factor to preserve the original aspect ratio.
- Resizes the image using bilinear interpolation.

### Step 2: Letterboxing

The image is padded to 640 × 640 using a background color of:

```python
(114, 114, 114)
```

This ensures that the image maintains its proportions without distortion.

### Step 3: ONNX Runtime Inference

The model is loaded once and cached using `@lru_cache(maxsize=1)`.

Inference uses:

```python
providers=["CPUExecutionProvider"]
```

The model input tensor has the shape:

```text
(1, 3, 640, 640)
```

The model output has the shape:

```text
(1, 11, 8400)
```

This contains four bounding-box coordinates and seven class scores across 8,400 prediction anchors.

### Step 4: Confidence Filtering and NMS

- Selects the highest-scoring class for each prediction.
- Retains candidates with confidence ≥ 0.001.
- Applies greedy non-maximum suppression separately for each class.
- Uses an IoU threshold of 0.7.
- Allows up to 300 detections per class.

The low confidence floor retains candidates for evaluation and precision-recall calculations. The restocking function applies the stricter gap confidence threshold of 0.5.

### Step 5: Bounding-Box Coordinate Mapping

The predicted coordinates are mapped back to the original image dimensions.

The detector clips boxes to the image boundaries and removes invalid or degenerate boxes.

### Detection Output Format

The detector returns a list of dictionaries:

```python
{
    "label": "Biscuits",
    "box": [x1, y1, x2, y2],
    "score": 0.98
}
```

Supported labels:

```python
[
    "Biscuits",
    "Cereal",
    "Juice",
    "Soap",
    "Noodles",
    "Tea",
    "gap"
]
```

Bounding boxes use original image pixel coordinates, and detections are sorted by descending confidence score.

## 8. Planogram-Based Restocking – shelf/restock.py

The restocking function is:

```python
restock(
    detections_by_image: dict[str, list[dict]],
    planogram: dict[str, dict]
) -> list[str]
```

It converts detected empty shelf gaps into actionable restocking instructions.

### Processing Steps

1. Iterates through images in planogram dictionary order.
2. Selects detections labeled `gap` with confidence ≥ 0.5.
3. Calculates the center coordinates of each qualifying gap.
4. Matches the vertical center to the shelf interval `[y1, y2)`.
5. Matches the horizontal center to the product-section interval `[x1, x2)`.
6. Counts gaps within each product section.
7. Generates restocking instructions in planogram order.

The implementation uses half-open intervals to handle boundary coordinates consistently.

The output uses singular `gap` for one empty facing and plural `gaps` for multiple empty facings.

Example:

```text
Aisle 1, bay 1, shelf 1: 1 gap, restock Cereal
Aisle 1, bay 1, shelf 1: 2 gaps, restock Biscuits
Aisle 1, bay 1, shelf 2: 2 gaps, restock Soap
```

## 9. Windows Installation and Setup

Open PowerShell in the project root directory.

### Step 1: Create and Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, allow local activation scripts for the current user:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Step 2: Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The runtime requirements include NumPy, Pillow, ONNX Runtime, and pytest.

**Optional:** Install these packages only if running the classical `model1/` baseline separately:

```powershell
pip install opencv-python joblib scikit-learn
```

## 10. Dataset Generation

Generate your personalized, deterministic 300-image synthetic shelf dataset using the email address associated with your AZ4C assignment invitation.

```powershell
python data/generate.py --me your.email@example.com
```

Replace `your.email@example.com` with the actual email address used for your AZ4C assignment invitation.

The generator converts the lowercased email into a SHA-256-based seed using `seed_of()`. This makes the dataset reproducible for the same email address.

### Generated Dataset Files

The generator creates the following files inside `data/shelves/`:

| Generated file | Description |
|---|---|
| `images/shelf_0001.jpg` – `shelf_0300.jpg` | 300 synthetic 640 × 480 RGB shelf photographs |
| `labels/` | Normalized YOLO annotations |
| `labels.json` | Pixel-coordinate ground-truth bounding boxes |
| `planogram.json` | Location, shelf intervals, and product-section coordinates |
| `restock.txt` | Ground-truth restocking instructions |
| `train.txt` | First 250 images for training |
| `val.txt` | Last 50 images for validation |
| `data.yaml` | Ultralytics dataset configuration |

**Important dataset instructions:**

- Generate the dataset before running dataset-dependent tests.
- Use the email address associated with your AZ4C assignment invitation.
- Do not manually edit the generated files.
- Do not commit `data/shelves/` to GitHub; it is excluded through `.gitignore`.
- Use the same email address whenever you need to reproduce the dataset.

## 11. Running the Tests

Run the complete test suite from the repository root with the virtual environment activated:

```powershell
pytest -q
```

Alternatively:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### Test Coverage – 11 Tests

**`tests/test_sample.py` – 3 tests**

- Restocking format and ordering.
- Detection output dictionary format.
- Per-shelf gap-count accuracy (at least 80%) on the first 10 generated images.

**`tests/test_restock.py` – 8 tests**

- Confidence threshold boundary (0.49 versus 0.50).
- Missing confidence score fallback to 1.0.
- Multiple gaps in one product section.
- Left-to-right section sorting.
- Top-to-bottom shelf ordering.
- Planogram image ordering.
- Empty and missing inputs.
- Half-open interval boundaries `[x1, x2)` and `[y1, y2)`, and exact comparison with `restock.txt`.

Dataset-dependent tests require generated files inside `data/shelves/`. Generate the dataset first if those tests are skipped.

## 12. Usage Example – Detection and Restocking

```python
import json
from pathlib import Path
from shelf import detect, restock

# Run detection on a shelf photograph
image_path = Path("data/shelves/images/shelf_0001.jpg")
detections = detect(image_path)

print(f"Total detections: {len(detections)}")
print("Top detection:", detections[0])

# Load the store planogram
planogram = json.loads(
    Path("data/shelves/planogram.json").read_text()
)

sample_plan = {
    "shelf_0001.jpg": planogram["shelf_0001.jpg"]
}

# Generate restocking instructions
lines = restock(
    {"shelf_0001.jpg": detections},
    sample_plan
)

for line in lines:
    print(line)
```

## 13. Demo Execution and Actual Output

The project includes a demo that runs the trained ONNX model locally, detects products and empty gaps, generates restocking recommendations, and saves an annotated shelf image.

### Console Output

The following is the actual output observed when running the demo on `shelf_0001.jpg`:

```text
=================================================================
NIMBUS MART - EMPTY SHELF DETECTION DEMO
=================================================================

Image: data\shelves\images\shelf_0001.jpg
Total detections returned: 47

Top 5 detections:
  Cereal     score=0.9809 box=[192.2, 68.9, 246.1, 153.1]
  Cereal     score=0.9809 box=[7.1, 67.0, 60.0, 153.2]
  Cereal     score=0.9769 box=[66.1, 72.1, 122.9, 153.1]
  Tea        score=0.9765 box=[371.0, 393.0, 418.0, 458.9]
  Soap       score=0.9762 box=[6.6, 428.1, 50.9, 459.0]

Detections with score >= 0.50: 31
Confident empty gaps: 9

RESTOCK RECOMMENDATIONS
-----------------------------------------------------------------
Aisle 1, bay 1, shelf 1: 1 gap, restock Cereal
Aisle 1, bay 1, shelf 1: 2 gaps, restock Biscuits
Aisle 1, bay 1, shelf 2: 2 gaps, restock Soap
Aisle 1, bay 1, shelf 2: 1 gap, restock Biscuits
Aisle 1, bay 1, shelf 3: 3 gaps, restock Tea

ANNOTATED IMAGE
Saved to: demo_output\shelf_0001_detected.jpg

Legend: red boxes = empty gaps; green boxes = products.
This demo uses your local ONNX model and runs inference on CPU.
```

### Understanding the Demo Output

| Output | Result |
|---|---:|
| Total detections returned | 47 |
| Detections with confidence ≥ 0.50 | 31 |
| Confident empty gaps | 9 |
| Product and gap classes | 7 |

The demo demonstrates the complete pipeline:

1. Loads the shelf photograph.
2. Runs object detection using the local ONNX model.
3. Identifies product packs and empty shelf gaps.
4. Filters detections by confidence.
5. Maps confident gaps to the planogram.
6. Generates restocking recommendations.
7. Saves an annotated detection image.

### Annotated Detection Image

The demo generates an annotated image at:

```text
demo_output/shelf_0001_detected.jpg
```

The image uses:

- **Red bounding boxes:** Detected empty shelf gaps.
- **Green bounding boxes:** Detected product packs.
- **Detection labels and confidence scores:** Identify the predicted class and confidence.

If the image is committed to GitHub at `docs/images/shelf_0001_detected.jpg`, it can be displayed directly in this README:

![Nimbus Mart annotated shelf detection output](shelf_0001_detected.jpg)

The image above should be replaced with the actual generated demo image from your project.

## 14. Model File Location and Inference Requirements

| Property | Details |
|---|---|
| Model file | `shelf/weights/best.onnx` |
| Model size | 10,629,650 bytes (approximately 10.1 MB) |
| Inference engine | ONNX Runtime |
| Execution provider | CPUExecutionProvider |
| Input resolution | 640 × 640 |
| Input tensor | `(1, 3, 640, 640)` |
| Output shape | `(1, 11, 8400)` |
| Average CPU inference time | Approximately 0.1147 seconds per image |

The model path is resolved relative to `shelf/detector.py` using:

```python
Path(__file__).resolve().parent / "weights" / "best.onnx"
```

Therefore, detection does not depend on the current working directory.

Inference runs offline using ONNX Runtime, NumPy, and Pillow. No GPU, PyTorch, or internet connection is required during inference after the dependencies and model have been installed.

## 15. Evaluation Results – Synthetic Validation Split

The following results were measured on the 50-image held-out synthetic validation split.

The validation dataset contains:

- 50 images.
- 179 shelves.
- 265 ground-truth gaps.

Evaluation uses IoU threshold 0.5 and confidence threshold 0.5.

| Model | mAP@0.5 | Precision | Recall | Exact Shelf Gap Accuracy | Gap-Count MAE | CPU Time/Image |
|---|---:|---:|---:|---:|---:|---:|
| Model 1: HOG + Linear SVM | 5.64% | 19.07% | 10.27% | 22.35% (40/179) | 1.480 | 0.5240 s |
| Model 2: YOLO11n ONNX | 99.37% | 99.23% | 98.97% | 95.53% (171/179) | 0.050 | 0.1147 s |

### Result Summary

The YOLO11n ONNX model performed substantially better than the classical HOG + Linear SVM baseline on the generated validation dataset.

It achieved:

- 99.37% mAP@0.5.
- 99.23% precision.
- 98.97% recall.
- 95.53% exact shelf gap accuracy.
- 0.050 gap-count mean absolute error.
- Approximately 0.1147 seconds of CPU inference time per image.

**Important:** These results come exclusively from the 50-image synthetic validation dataset generated by `data/generate.py`. They do not establish equivalent performance on real supermarket photographs or the hidden evaluation dataset.

For detailed methodology, experiments, and model comparisons, see `RESEARCH.md`.

## 16. Limitations and Possible Future Improvements

### Synthetic-to-Real Domain Gap

The generated images use flat 2D pack graphics, distinct background colors, fixed canonical dimensions, and controlled shelf layouts.

Real supermarket images may contain:

- 3D perspective.
- Camera tilt.
- Shelf-edge reflections.
- Hand and trolley occlusions.
- Products pushed farther back on shelves.

Fine-tuning on real annotated shelf photographs would improve real-world reliability.

### Fixed Planogram Coordinates

The restocking function relies on static pixel boundaries for shelves and product sections.

Camera movement could shift these coordinates. Shelf-line calibration or homography alignment could help address this limitation.

### Multiple Adjacent Empty Facings

Several adjacent empty spaces may appear as one wide continuous gap rather than separate single-pack gaps.

Width-based facing estimation against the planogram could improve multi-gap counting.

### Low Confidence Floor in Detection

The detector uses `CONF_THRESHOLD = 0.001` to retain candidates for evaluation and precision-recall calculations.

Applications consuming detections directly for visualization should filter confidence scores, for example using `score >= 0.5`. The restocking function already applies this stricter threshold.

### Future Improvements

- Fine-tune the detector using real annotated supermarket shelf photographs.
- Add perspective correction and shelf calibration.
- Improve detection of multiple adjacent empty facings.
- Investigate INT8 ONNX quantization for edge devices.
- Evaluate the system on real camera images under different store conditions.

## 17. Licensing and Third-Party Dependencies

| Component | License | Notes |
|---|---|---|
| Ultralytics YOLO11n | AGPL-3.0 | Review licensing before commercial deployment |
| ONNX Runtime | MIT | Permissive open-source license |
| NumPy | BSD-3-Clause | Permissive open-source license |
| Pillow | HPND / MIT-CMU | Permissive open-source license |
| pytest | MIT | Permissive open-source license |
| OpenCV | Apache-2.0 | Used by optional baseline |
| scikit-learn | BSD-3-Clause | Used by optional baseline |
| joblib | BSD-3-Clause | Used by optional baseline |

The YOLO11n licensing terms should be reviewed before commercial deployment. Commercial use may require an appropriate Ultralytics license, distribution under applicable AGPL terms, or another compliant model and deployment approach.

## 18. AI Tools Used

ChatGPT and Antigravity were used during this project for:

- Development assistance.
- Debugging and code review.
- Documentation preparation.
- Project structure and implementation guidance.

Code, model outputs, and test results were verified locally against the project test suite.

## 19. Conclusion

This project delivers an offline, CPU-ready empty-shelf detection and restocking pipeline for Nimbus Mart.

It combines a fine-tuned YOLO11n model exported to ONNX with planogram-based gap mapping to generate actionable restocking instructions for store associates.

The classical HOG + Linear SVM baseline is retained for research and performance comparison.

The final model achieves 99.37% mAP@0.5 and 95.53% exact shelf gap accuracy on the synthetic validation split, while supporting offline CPU inference without requiring GPU hardware.

## 20. Author

**Shruti Chougale**

AZ4C Campus Challenge – Level 3  
Project: Empty Shelf Detection for Nimbus Mart

GitHub: [shrutiscoding](https://github.com/shrutiscoding)
