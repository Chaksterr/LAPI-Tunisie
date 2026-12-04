<h1><img src="web/static/logo.svg" alt="" width="40" align="absmiddle">&nbsp;LAPI Tunisie</h1>

**LAPI** (*Lecture Automatique des Plaques d'Immatriculation*, or ANPR in English) reads Tunisian license plates in photos and videos. It finds each vehicle and its plate, then reads the plate with a CRNN trained for this project.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CRNN-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11%20%2B%20ByteTrack-111F68)
![FastAPI](https://img.shields.io/badge/FastAPI-web%20app-009688?logo=fastapi&logoColor=white)
![Azure AI Vision](https://img.shields.io/badge/Azure%20AI%20Vision-OCR%20comparison-0078D4?logo=microsoftazure&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-experiment%20tracking-0194E2?logo=mlflow&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-models%20%2B%20Space-FFD21E?logo=huggingface&logoColor=black)
![Datadog](https://img.shields.io/badge/Datadog-monitoring-632CA6?logo=datadog&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-CI%2FCD-2088FF?logo=githubactions&logoColor=white)

<p align="center">
  <img src="figures/video/demo.gif" alt="Video mode: each vehicle is tracked, and its plate appears once enough readings agree" width="640">
</p>
<p align="center"><em>Video mode on a street in El Menzah (Tunis).</em><br>
  <img src="figures/video/legend-green.svg" width="12" height="12" alt="green"> <b>Green</b>: plate accepted (votes / readings)
  &nbsp;&nbsp;&nbsp;
  <img src="figures/video/legend-orange.svg" width="12" height="12" alt="orange"> <b>Orange "?"</b>: not enough readings
  &nbsp;&nbsp;&nbsp;
  <img src="figures/video/legend-yellow.svg" width="12" height="12" alt="yellow"> <b>Yellow</b>: plate box
</p>

---

## 1. Architecture

![System architecture](figures/architecture/architecture.svg)

A photo goes through four stages: detection, normalization, recognition and validation. In a video, the same stages run on each tracked vehicle, and a vote chooses its plate. All of it is in one module, [`anpr.py`](anpr.py), used by the web app, the command line and the evaluation notebook.

---

## 2. Data

| Dataset | Content | Used for |
|---|---|---|
| [Tunisian Licensed Plates](https://www.kaggle.com/datasets/achrafkhazri/labeled-licence-plates-dataset) (Kaggle) | 709 annotated photos (567 training, 142 test) | plate detector |
| Zindi *AI Hack Tunisia 2* | 900 annotated photos and 900 plate crops with their text | plate detector, CRNN |
| COCO | 80 classes, including vehicles | vehicle detector (pre-trained) |
| [`labels/test_labels.csv`](labels/test_labels.csv) | text of the 50 test photos, typed by hand | evaluation of the full system |
| YouTube, channel [ONLY RAW POV](https://www.youtube.com/channel/UClydLbAEvjeXdDsNNPljN_w) | three clips of driving in Tunis | test of the video mode |

The data stays on Kaggle, Zindi and YouTube; it is not in this repository. Two-line plates were left out of the CRNN training, because the CRNN reads a single line of text.

---

## 3. Image pipeline

| Step | Method | Function in [`anpr.py`](anpr.py) |
|---|---|---|
| 1. Image enhancement | Non-Local Means denoising, CLAHE on the luminance channel, automatic gamma correction; off by default | `enhance_scene` |
| 2. Vehicle detection | YOLO11s pre-trained on COCO (car, motorcycle, bus, truck) | `detect_vehicles` |
| 3. Plate detection | YOLO11n trained on 1,404 Tunisian images; searched inside each vehicle, then in the whole image if nothing is found | `find_plates` |
| 4. Preprocessing | crop with a margin, 90° rotation if needed, deskew (Canny + Hough), CLAHE, Otsu thresholding | `preprocess_steps` |
| 5. Character reading | CRNN (CNN + BiLSTM) trained with the CTC loss; EasyOCR as the baseline; Azure AI Vision (cloud) for comparison | `read_crnn`, `read_easyocr`, `read_azure` |
| 6. Validation | regular expressions for the Tunisian formats; a reading outside the format is marked uncertain | `validate` |

**Why two detectors?** Searching for the plate inside each vehicle links every plate to its vehicle and lets the system pick the main plate of the photo. It does not reduce the number of false boxes; its value is the vehicle-plate association, which the video mode also relies on.

---

## 4. Video mode

> **Note.** The same pipeline also works on videos ([`run_video`](anpr.py)): each vehicle is tracked with ByteTrack and its plate is chosen by a vote over several readings. From the command line: `python anpr.py path/to/clip.mp4 --stride 3`, which writes an annotated video and a CSV with one row per vehicle.

---

## 5. Models

| Model | Job | Origin |
|---|---|---|
| **YOLO11s** | finds the vehicles | used as it is (COCO weights) |
| **YOLO11n** | finds the plate in each vehicle | **trained for this project** |
| **CRNN** | reads the characters | **trained for this project** |
| **ByteTrack** | follows each vehicle in a video | used as it is (not a neural network) |
| EasyOCR, Azure AI Vision | general-purpose OCRs | comparison only |

### Plate detector: YOLO11n

YOLO11n is a small object detector (2.6 M parameters, 5.5 MB), already trained on COCO. We **fine-tune** it on Tunisian plates so it learns one class: *plate*.

| | |
|---|---|
| **Data** | 1,404 training images (504 Kaggle + 900 Zindi), 56 validation, 142 test; 7 duplicates removed |
| **Training** | 640 × 640 images, batch 16, up to 60 epochs, stops after 15 epochs without progress |

Notebook: [`02-anpr-plate-detector-training`](notebooks/02-anpr-plate-detector-training.ipynb).

### Character reader: CRNN

The CRNN reads the whole plate at once, like a line of text, without cutting it into characters:

1. a **CNN** turns the 32 × 128 grey plate into 31 columns of features;
2. a **BiLSTM** reads these columns in both directions, so each one knows its neighbours;
3. **CTC** picks a character for each column, then merges repeats and removes blanks: `--11-0-66-T-5-6-9-0` → `106T5690`.

With the CTC loss, the network learns from the plate text alone, without marking where each character is.

| | |
|---|---|
| **Data** | 886 one-line Zindi crops: 792 train, 94 validation, split **by plate number** (no plate in both) |
| **Training** | from scratch with PyTorch, Adam (lr 0.001), random image changes after epoch 10, up to 200 epochs |
| **Size** | 2.2 M parameters (8.8 MB), fast enough for a CPU |

![CRNN training curves](figures/crnn-ocr/training_curves.png)

Notebook: [`03-anpr-crnn-ocr-training`](notebooks/03-anpr-crnn-ocr-training.ipynb).

---

## 6. Evaluation

The full pipeline is tested on **50 hand-labeled photos** never seen during training, with two metrics: *exact match* (plates read fully right) and *CER* (character error rate). All numbers come from [`evaluation/`](evaluation/) (notebook [`05-anpr-evaluation`](notebooks/05-anpr-evaluation.ipynb), and [`evaluate_azure.py`](evaluation/azure/evaluate_azure.py) for Azure).

| | EasyOCR (baseline) | Azure AI Vision (cloud) | **Trained CRNN** |
|---|---|---|---|
| Plates read fully right | 50% | 84% | **88%** |
| Character error rate | 0.242 | 0.045 | **0.025** |
| Valid Tunisian format | 56% | 88% | **100%** |
| Time per photo | 0.09 s | 0.56 s | **0.05 s** |
| Works offline | yes | no | **yes** |

**Plate detector (YOLO11n), 142 test images:** precision 0.990, recall 0.993, mAP50 0.995. The right plate is found on all 50 photos, so every error comes from the reading step.

**What we learned**
- **The CRNN beats both other readers**, ten times faster than Azure and offline. Azure often reads the Arabic word تونس as digits.
- **The two readers fail on different plates:** at least one of them is right on 48 of the 50 photos.
- **Image enhancement and plate preprocessing do not help the CRNN**, which reads raw grey plates best. A smaller crop margin (2–5% instead of 8%) reaches 94% ([`margin_ablation.csv`](evaluation/final/margin_ablation.csv)).
- **The 6 CRNN errors** are each one wrong or missing digit, and 5 of these plates are tilted by 11° to 20°.

![The six CRNN failures](figures/evaluation/failure_cases.png)

---

## 7. Web application

After the [installation](#installation), start the server from the project folder:

```bash
uvicorn web.server:app --port 8000
```

Then open [http://localhost:8000](http://localhost:8000) in a browser. Stop the server with `Ctrl + C`.

<table>
  <tr>
    <td width="50%"><img src="figures/app/photo.png" alt="Photo check"></td>
    <td width="50%"><img src="figures/app/video.png" alt="Video check"></td>
  </tr>
  <tr>
    <td align="center"><em>Photo check: the plate, its status and the check record</em></td>
    <td align="center"><em>Video check: annotated video, summary and one row per vehicle</em></td>
  </tr>
</table>

The images in these screenshots come from the first test clip ([source](https://www.youtube.com/watch?v=_8f8BOJI-SA)).

---

## 8. Getting started

**Requirements:** Python 3.12 and [uv](https://docs.astral.sh/uv/). An NVIDIA GPU is optional: everything runs on the CPU. The trained models are already in [`models/`](models/); `yolo11s.pt` is downloaded on first use.

### Installation

```bash
git clone https://github.com/Chaksterr/LAPI-Tunisie.git
cd LAPI-Tunisie
uv sync --extra app        # web app (use --extra training for the notebooks, --extra all for everything)
```

### Run

```bash
uv run --extra app uvicorn web.server:app --port 8000      # web app on http://localhost:8000
uv run python anpr.py data/videos/clip.mp4 --stride 3      # a video from the command line
uv run --extra training jupyter lab                         # the notebooks
```

For a specific PyTorch build (CPU only, or CUDA 13), run `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` (or `.../whl/cu130`), then use `uv run --no-sync`. On Google Colab, use [`requirements.txt`](requirements.txt). The optional Azure reader needs an endpoint and key in `.env` (see [`.env.example`](.env.example)).

### Use it in Python

```python
import anpr

anpr.load_models("models/plate_detector.pt", "models/crnn.pth", "models/yolo11s.pt", use_easyocr=False)
img, _ = anpr.load_image("photo.jpg")
_, _, results = anpr.run_image(img, ocr="crnn")
print(anpr.main_plate(results)["text"])          # 263 تونس 7597
```

The trained models are also on Hugging Face: [`Chakster/lapi-tunisie-plate-detector`](https://huggingface.co/Chakster/lapi-tunisie-plate-detector) and [`Chakster/lapi-tunisie-crnn`](https://huggingface.co/Chakster/lapi-tunisie-crnn).

### Notebooks

They ran on Kaggle (T4 GPU), in order; their results are already saved in [`evaluation/`](evaluation/) and [`figures/`](figures/).

| Notebook | Content |
|---|---|
| [`01-anpr-data-exploration`](notebooks/01-anpr-data-exploration.ipynb) | the two datasets |
| [`02-anpr-plate-detector-training`](notebooks/02-anpr-plate-detector-training.ipynb) | plate detector training and test |
| [`03-anpr-crnn-ocr-training`](notebooks/03-anpr-crnn-ocr-training.ipynb) | CRNN training |
| [`04-anpr-pipeline`](notebooks/04-anpr-pipeline.ipynb) | the six steps assembled |
| [`05-anpr-evaluation`](notebooks/05-anpr-evaluation.ipynb) | full evaluation and failures |

---

## 9. MLOps

The [`mlops/`](mlops/) folder turns the notebooks into a repeatable cycle: **every new model is tested the same way, and it replaces the model in production only if it is better.** It never modifies the demo above.

**Try it online: [huggingface.co/spaces/Chakster/lapi-tunisie](https://huggingface.co/spaces/Chakster/lapi-tunisie)**: the models run in your browser, so the photo is never sent to a server.

![MLOps cycle](figures/mlops/mlops_architecture.svg)

| Step | What it does | Tool |
|---|---|---|
| 1. Train | trains YOLO11n and the CRNN with the settings of `params.yaml` | PyTorch, MLflow |
| 2. Test | reads the 50 test photos: exact match and CER | MLflow |
| 3. Gate | keeps the model only if it reaches 88% **and** beats the current one | |
| 4. Champion | publishes the model with the tag `champion` | Hugging Face |
| 5. Online | runs the champion in the browser (90% on the 50 photos) | Hugging Face Space, ONNX |
| 6. Monitor | follows speed, confidence and invalid readings of the server app | Datadog |

**GitHub Actions** runs the tests at every push, and publishes the Space in one click.

**Run one cycle** (from the `mlops/` folder, after `uv sync` and filling `.env` from `.env.example`):

```bash
uv run python pipeline/evaluate.py         # test the models on the 50 photos
uv run python pipeline/gate.py             # accepted or rejected
uv run python pipeline/register.py --yes   # publish the new champion
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # see every run
```

---

## 10. Repository structure

```
LAPI-Tunisie/
├── anpr.py                 the pipeline: photos (steps 1 to 6), videos (tracking, vote) and a command line
├── web/
│   ├── server.py           FastAPI server: /api/analyze (photo), /api/video (upload, progress, results)
│   └── static/             interface: index.html, style.css, app.js, offline fonts and Tailwind (vendor/)
├── models/                 plate_detector.pt (5.5 MB), crnn.pth (8.8 MB); yolo11s.pt is downloaded on first use
├── notebooks/              exploration, training, pipeline, evaluation (Kaggle)
├── evaluation/
│   ├── crnn-ocr/           CRNN training history and predictions
│   ├── pipeline/           comparison with and without enhancement
│   ├── final/              reader comparison, ablations, failures
│   └── azure/              Azure AI Vision against the CRNN on the 50 photos (script and results)
├── figures/
│   ├── architecture/       architecture diagram: SVG for GitHub, PNG for the report, and its generator script
│   ├── mlops/              MLOps cycle diagram (SVG)
│   ├── app/                screenshots of the web application
│   ├── video/              animated demo of the video mode
│   └── ...                 notebook figures, sorted by step
├── labels/                 text of the 50 hand-labeled test photos
├── docs/                   pipeline steps 1 to 3 explained
├── mlops/                  MLOps cycle, separate uv project (section 9)
│   ├── params.yaml         training and pipeline settings, quality gate thresholds
│   ├── pipeline/           prepare, train, evaluate, gate, register, ONNX export (+ shared helpers)
│   ├── serving/            the web app with champion models, /health and Datadog metrics
│   ├── space-static/       browser version (JavaScript + ONNX models): the public Hugging Face Space
│   └── tests/              plate rules, quality gate, app
├── .github/workflows/      CI of the MLOps part (lint, tests, manual deploy of the static Space)
├── .env.example            Azure endpoint and key to fill in (optional), copied to .env
├── data/                   not versioned: local video clips and results of the web application
├── pyproject.toml          uv project: base inference deps + app/training/azure extras
├── uv.lock                 locked dependency versions for local uv installs
├── .python-version         Python 3.12 for uv
└── requirements.txt        flat list kept for Google Colab / pip-only environments
```

---

## 11. Limitations

- The photo data is almost all daytime, without rain, with parked cars.
- Only standard one-line plates are read (no NT plates, rental plates or two-line plates).
- CRNN errors keep a valid format, so a visual check is still needed.
- The photo evaluation covers only 50 photos; the CRNN validation score varies from 90.4% to 94.7% from one training run to another.
- In video, far plates stay unreadable, the tracker sometimes splits one vehicle into two IDs, and the accuracy of the voted plates is not yet measured.

---

## 12. Future work

| Area | Planned work |
|---|---|
| **Hard conditions** | test at night and in rain, to measure the real value of image enhancement |
| **Tilted plates** | a more robust deskew; tilt causes 5 of the 6 failures |
| **Combined readers** | mark a plate uncertain when the CRNN and Azure disagree |
| **Video** | label the test clips to measure the vote, and merge duplicate track IDs |
| **Other formats** | two-line, NT and rental plates |

---

## 13. Authors

**Mohamed Ali Djemal** and **Ahmed Chakcha**, final-year Data Engineering students

Course: Computer Vision · Faculty of Sciences of Sfax
