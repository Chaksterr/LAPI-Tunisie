<img src="web/static/logo.svg" alt="LAPI Tunisie logo" width="84" align="left">

# LAPI Tunisie

**Automatic recognition of Tunisian license plates**, from the vehicle photo to the validated number.

<br clear="left">

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CRNN-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-preprocessing-5C3EE8?logo=opencv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-web%20app-009688?logo=fastapi&logoColor=white)

Project for the course *Computer Vision and Applications*, Faculty of Sciences of Sfax.

```mermaid
flowchart LR
    A(["Vehicle photo"]) --> B["LAPI Tunisie"] --> C(["117 تونس 3989"])
```

The system detects vehicles, locates the plate, straightens it, reads its characters with a CRNN trained for this project, then checks that the result follows the Tunisian format. A web application makes it usable without writing code.

![Example of the full pipeline on one photo](figures/pipeline/full_pipeline_83.png)

## Contents

1. [Main results](#main-results)
2. [Pipeline](#pipeline)
3. [Data](#data)
4. [Models](#models)
5. [Evaluation](#evaluation)
6. [Web application](#web-application)
7. [Running the project](#running-the-project)
8. [Repository structure](#repository-structure)
9. [Limitations](#limitations)
10. [Future work](#future-work)

---

## Main results

Measured on 50 hand-labeled test photos, never seen during training.

| | EasyOCR (baseline) | **Trained CRNN** |
|---|---|---|
| Plates read fully correct | 50% | **88%** |
| Character error rate (CER) | 0.242 | **0.025** |
| Readings in a valid format | 56% | **100%** |
| Time per photo (T4 GPU) | 0.09 s | **0.05 s** |

| Plate detector (142 test images) | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLO11n | 0.990 | 0.993 | 0.995 | 0.732 |

In short: detection is no longer the problem (the right plate is found on all 50 photos), and a CRNN trained on Tunisian plates reads much better than a general-purpose OCR.

---

## Pipeline

```mermaid
flowchart LR
    IN(["Photo"]) --> S1["1. Enhancement<br/>(optional)"]
    S1 --> S2["2. Vehicles<br/>YOLO11s"]
    S2 --> S3["3. Plate<br/>YOLO11n"]
    S3 --> S4["4. Preprocessing<br/>deskew"]
    S4 --> S5["5. Reading<br/>CRNN + CTC"]
    S5 --> S6["6. Validation<br/>Tunisian format"]
    S6 --> OUT(["117 تونس 3989"])
```

| Step | Method | Function in [`anpr.py`](anpr.py) |
|---|---|---|
| 1. Image enhancement | Non-Local Means denoising, CLAHE on the luminance channel, automatic gamma; off by default | `enhance_scene` |
| 2. Vehicle detection | YOLO11s pre-trained on COCO (car, motorcycle, bus, truck) | `detect_vehicles` |
| 3. Plate detection | YOLO11n trained on 1,404 images; searched inside each vehicle, then in the whole image if nothing is found | `find_plates` |
| 4. Preprocessing | crop with a margin, 90° rotation if needed, deskew (Canny + Hough), CLAHE, Otsu | `preprocess_steps` |
| 5. Character reading | CRNN (CNN + BiLSTM) trained with the CTC loss; EasyOCR as the baseline | `read_crnn`, `read_easyocr` |
| 6. Validation | regular expressions for the Tunisian formats; a reading outside the format is marked uncertain | `validate` |

**Why two detectors?** Searching for the plate inside a vehicle links each plate to its vehicle and lets the system pick the main plate of the photo. This step does not reduce the number of false boxes; its value is the vehicle-plate association.

Steps 1 to 3 are explained in detail in [docs/pipeline-steps-1-3.md](docs/pipeline-steps-1-3.md).

The preprocessing steps on one plate:

![Preprocessing steps on one plate](figures/pipeline/plate_preprocessing_steps.png)

---

## Data

| Dataset | Content | Used for |
|---|---|---|
| [Tunisian Licensed Plates](https://www.kaggle.com/datasets/achrafkhazri/labeled-licence-plates-dataset) (Kaggle) | 709 annotated photos (567 training, 142 test) | plate detector |
| Zindi *AI Hack Tunisia 2* | 900 annotated photos and 900 plate crops with their text | plate detector, CRNN |
| COCO | 80 classes, including vehicles | vehicle detector (pre-trained) |
| [`labels/test_labels.csv`](labels/test_labels.csv) | text of 50 test photos, typed by hand | evaluation of the full system |

The data stays on Kaggle and Zindi; it is not in this repository. Two-line plates were left out of the CRNN training, because the CRNN reads a single line of text.

---

## Models

### Plate detector: YOLO11n

A light model (5.5 MB) fine-tuned from the COCO weights on 1,404 images from the two Tunisian datasets. It reaches an mAP50 of 0.995 on the 142 test images.

Notebook: [`anpr-plate-detector-training`](notebooks/anpr-plate-detector-training.ipynb).

### Character reader: CRNN

| Element | Choice |
|---|---|
| Input | grayscale plate, 32 × 128 pixels, values in [-1, 1] |
| Convolutional part | 7 convolutions with batch normalization |
| Sequential part | 2 BiLSTM layers of 128 units |
| Output | 12 classes: the CTC blank, the digits 0 to 9, and `T` (for تونس) |
| Training | CTC loss, greedy decoding |
| Best model | epoch 91: 94.7% of validation plates fully correct, CER of 0.009 |

![CRNN training curves](figures/crnn-ocr/training_curves.png)

Notebook: [`anpr-crnn-ocr-training`](notebooks/anpr-crnn-ocr-training.ipynb).

---

## Evaluation

The evaluation answers five questions, one per subsection. All tables are stored in [`evaluation/`](evaluation/) and are produced by the [`anpr-evaluation`](notebooks/anpr-evaluation.ipynb) notebook.

| Question | Answer |
|---|---|
| 1. Does the detector find the plates? | Yes: mAP50 of 0.995, and the right plate on all 50 test photos |
| 2. Which reader is better? | The CRNN: 88% of plates fully correct, against 50% for EasyOCR |
| 3. Does image enhancement help? | No: same score for the CRNN, and about 25 times slower |
| 4. Does plate preprocessing help? | It helps EasyOCR, not the CRNN |
| 5. Where does the system still fail? | On tilted plates: 5 of the 6 CRNN failures |

### Test sets and metrics

| Test set | Size | Used to measure |
|---|---|---|
| Detector test split | 142 images | plate detection |
| Validation plate crops | 94 crops | the reader alone, on a plate already cut out |
| Hand-labeled photos | 50 photos | the full pipeline, from the photo to the text |

| Metric | Meaning |
|---|---|
| Precision, recall | share of predicted boxes that are right; share of real plates that are found |
| mAP50, mAP50-95 | overall detection quality, with a loose (0.5) or strict (0.5 to 0.95) overlap threshold |
| Exact match | share of plates read fully correct; a single wrong character counts as a failure |
| CER | character error rate: the Levenshtein distance divided by the text length |
| Valid format | share of readings that follow the Tunisian format |

### 1. Plate detection

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLO11n (142 test images) | 0.990 | 0.993 | 0.995 | 0.732 |

In the full pipeline, the right plate is found on all 50 photos. Every remaining error comes from the reading step.

### 2. EasyOCR against the CRNN

| Test set | Reader | Exact match | CER | Valid format |
|---|---|---|---|---|
| 94 plate crops | EasyOCR | 33.0% | 0.251 | 51.1% |
| | **CRNN** | **94.7%** | **0.009** | **100%** |
| 50 photos (full pipeline) | EasyOCR | 50.0% | 0.242 | 56.0% |
| | **CRNN** | **88.0%** | **0.025** | **100%** |

The CRNN is better on both test sets. Its score is lower in the full pipeline (88%) than on the crops (94.7%): the photos are different, and the plate is then cut out by the detector and not by hand.

### 3. With and without image enhancement

| Reader | Enhancement | Exact match | CER | Time per photo |
|---|---|---|---|---|
| EasyOCR | no | 50% | 0.242 | 0.09 s |
| EasyOCR | yes | 42% | 0.247 | 1.25 s |
| CRNN | no | **88%** | **0.025** | **0.05 s** |
| CRNN | yes | 88% | 0.044 | 1.19 s |

Enhancement brings no gain on these daytime photos and makes the computation about 25 times slower. It stays available as an option for dark photos, but it is off by default.

### 4. Effect of plate preprocessing

Exact match on the 50 photos, depending on the image given to the reader:

| Image given to the reader | EasyOCR | CRNN |
|---|---|---|
| gray plate, no processing | 22% | **88%** |
| CLAHE | 44% | **88%** |
| deskew | 24% | 86% |
| deskew + CLAHE | **48%** | 82% |
| binarization (Otsu) | 22% | 6% |

Preprocessing doubles the EasyOCR score, but it does not help the CRNN: the CRNN learned on raw gray plates and reads that kind of image best. Binarization drops it to 6%.

### 5. Failure analysis

Outcome of the 50 photos for each reader:

| Reader | Correct | Wrong text, valid format | Wrong text, invalid format | Plate not found |
|---|---|---|---|---|
| EasyOCR | 25 | 3 | 22 | 0 |
| CRNN | 44 | 6 | 0 | 0 |

The 6 CRNN failures are single-digit errors (one digit wrong or missing), and 5 of them are plates tilted by 11° to 20°. Because the text produced keeps a valid format, the validation step cannot catch them.

![The six CRNN failures](figures/evaluation/failure_cases.png)

---

## Web application

The application ([`web/`](web/)) is built with FastAPI and Tailwind. It runs on a PC without a GPU and sends no data outside. Its interface is in French.

| Tab | Role |
|---|---|
| **Contrôle** (check) | drop a photo, see the plate read, its confidence level and the check record; correct, copy or print the result |
| **Registre** (register) | history of the checks, stored in the browser, with CSV export |
| **Fonctionnement** (how it works) | the pipeline shown step by step, with the intermediate images of the last photo analyzed |
| **Vidéo** | planned, not available yet |

The **Réglages** (settings) panel sets the detection sensitivity, the reader (CRNN or EasyOCR), the image enhancement for dark photos, and the light or dark theme.

---

## Running the project

### Web application

The trained models are already in [`models/`](models/). The vehicle model (`yolo11s.pt`, 18 MB) is downloaded automatically on the first launch.

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
uvicorn web.server:app --port 8000
```

Then open `http://localhost:8000`.

### In a Python script

```python
import anpr

anpr.load_models("models/plate_detector.pt", "models/crnn.pth")
img, _ = anpr.load_image("photo.jpg")
scene, vehicles, results = anpr.run_image(img, ocr="crnn")
print(anpr.main_plate(results)["text"])
```

### Notebooks

They run on Kaggle (T4 GPU), in this order:

| Notebook | Content |
|---|---|
| [`anpr-data-exploration`](notebooks/anpr-data-exploration.ipynb) | exploration of the two datasets |
| [`anpr-plate-detector-training`](notebooks/anpr-plate-detector-training.ipynb) | training and testing of the plate detector |
| [`anpr-crnn-ocr-training`](notebooks/anpr-crnn-ocr-training.ipynb) | training of the CRNN |
| [`anpr-pipeline`](notebooks/anpr-pipeline.ipynb) | assembly of the six steps, comparison with and without enhancement |
| [`anpr-evaluation`](notebooks/anpr-evaluation.ipynb) | full evaluation and failure analysis |

---

## Repository structure

```
LAPI-Tunisie/
├── anpr.py                 the full pipeline (steps 1 to 6)
├── web/
│   ├── server.py           FastAPI server (/api/analyze, /api/status)
│   └── static/             interface: index.html, style.css, app.js
├── notebooks/              exploration, training, pipeline, evaluation
├── models/                 plate_detector.pt (5.5 MB), crnn.pth (8.8 MB)
├── evaluation/
│   ├── crnn-ocr/           CRNN training history and predictions
│   ├── pipeline/           comparison with and without enhancement
│   └── final/              reader comparison, ablations, failures
├── figures/                notebook figures, sorted by step
├── labels/                 50 hand-labeled test photos
├── docs/                   pipeline steps 1 to 3 explained
├── LAPI-Tunisie_v1.pdf     project paper
└── requirements.txt
```

---

## Limitations

- The data is almost all daytime, without rain, with parked cars.
- Only standard one-line plates are read (no NT plates, rental plates or two-line plates).
- CRNN errors keep a valid format, so a visual check is still needed.
- The end-to-end evaluation covers only 50 photos; the CRNN validation score varies from 90.4% to 94.7% from one training run to another.

---

## Future work

| Area | Planned work |
|---|---|
| **Video** | track each vehicle from frame to frame and vote over the successive readings, to correct single-frame errors |
| **Tilted plates** | a more robust deskew, or CRNN training with rotations; tilt is the cause of 5 failures out of 6 |
| **Other formats** | two-line plates, NT plates and rental plates |
| **Hard conditions** | night photos, rain and moving vehicles, to measure the real value of image enhancement |

---

## Authors

**Mohamed Ali Djemal** and **Ahmed Chakcha**

Course: Computer Vision · Faculty of Sciences of Sfax

> **Note:** the project paper is available here: [LAPI-Tunisie_v1.pdf](LAPI-Tunisie_v1.pdf).
