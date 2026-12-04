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

**Main pipeline**

- **YOLO11s** finds the vehicles. *Used as it is.*<br>
  An object detector: in one pass over the image, it predicts boxes and classes. COCO weights, no extra training.
- **YOLO11n** finds the plate inside each vehicle. *Trained for this project.*<br>
  The smallest version of the same detector, fine-tuned on Tunisian plates with a single class: *plate*.
- **CRNN** reads the characters. *Trained for this project.*<br>
  A CNN that extracts visual features, then a BiLSTM that reads them as a sequence. Trained from scratch.
- **ByteTrack** follows each vehicle in a video. *Used as it is.*<br>
  Not a neural network: it links the boxes of two frames by their position and overlap.

**Comparison only**

- **EasyOCR**: a general-purpose OCR, not specific to plates, used as the baseline.
- **Azure AI Vision**: Microsoft's commercial OCR (Read), called through an API. Optional; the plate image is sent to Microsoft.

### Plate detector: YOLO11n

YOLO (*You Only Look Once*) predicts boxes and a confidence score for each one in a single pass over the image. We start from YOLO11n (2.6 million parameters, 5.5 MB), already trained on COCO, and **fine-tune** it: training continues on our images so that it learns one new class, *plate*.

**Data**
- **Training:** 1,404 images (504 Kaggle + 900 Zindi), with the plate box drawn by hand.
- **Validation / test:** 56 / 142 Kaggle images. Validation picks the best epoch; the test set is used only once, at the end.
- **Cleaning:** 7 duplicate photos removed by comparing file hashes (MD5), so no photo is in two sets.

**Training**
- **Image size:** 640 × 640 pixels; every image is resized to this before entering the network.
- **Epochs:** up to 60, with *early stopping*: training stops when validation has not improved for 15 epochs.
- **Batch size:** 16 images per weight update.

Notebook: [`02-anpr-plate-detector-training`](notebooks/02-anpr-plate-detector-training.ipynb).

### Character reader: CRNN

A **CRNN** (*Convolutional Recurrent Neural Network*) reads the whole plate at once, like a line of text, without cutting it into separate characters. It was trained from scratch with PyTorch.

**How it reads a plate**

1. **CNN.** Seven convolution layers (each with batch normalization and ReLU) turn the 32 × 128 grey image into 31 columns of 256 numbers. Each column describes one vertical slice of the plate.
2. **BiLSTM.** Two bidirectional LSTM layers (128 units each way) read the 31 columns from left to right and from right to left, so each column also "knows" its neighbours. This helps to tell similar digits apart.
3. **CTC.** For each column, the network scores 12 classes: a *blank*, the digits 0 to 9, and `T` for تونس. *Greedy decoding* keeps the best class per column, merges repeats and removes blanks: `--11-0-66-T-5-6-9-0` becomes `106T5690`.

The **CTC loss** (*Connectionist Temporal Classification*) lets the network learn from the plate text alone (`106T5690`), without anyone marking where each character is in the image.

**Data**
- **Crops:** 886 one-line plate crops from Zindi, each with its text (two-line plates removed).
- **Split:** 792 train / 94 validation, **by plate number**: the same plate is never in both sets, so validation measures reading of unseen plates.

**Training**
- **Input:** grey, 32 × 128 pixels, values in [-1, 1]; a small fixed size keeps the model fast.
- **Size:** 2.2 million parameters (8.8 MB), small enough to run on a CPU.
- **Optimizer:** Adam, learning rate 0.001, halved when validation stops improving.
- **Data augmentation:** after 10 epochs, 70% of the images get random changes (margin, rotation ±5°, perspective, brightness, blur, noise), so the model sees more varied plates than the 792 real ones.
- **Epochs:** up to 200, with early stopping after 30 epochs without progress; the best epoch is kept.

![CRNN training curves](figures/crnn-ocr/training_curves.png)

Notebook: [`03-anpr-crnn-ocr-training`](notebooks/03-anpr-crnn-ocr-training.ipynb).

---

## 6. Evaluation

The photo pipeline is evaluated on the 50 hand-labeled test photos with two metrics: the share of plates read fully correctly (*exact match*) and the character error rate (CER: the Levenshtein distance divided by the length of the true text). Every table below comes from a CSV file in [`evaluation/`](evaluation/), produced by the [`05-anpr-evaluation`](notebooks/05-anpr-evaluation.ipynb) notebook, except the Azure results, produced locally by [`evaluate_azure.py`](evaluation/azure/evaluate_azure.py) with the same method (the CRNN, run again with this script, gives the same 88% and 0.025 as in the notebook).

### Summary

**Full system on photos.** Measured on the 50 test photos, never seen during training.

| | EasyOCR (baseline) | Azure AI Vision (cloud) | **Trained CRNN** |
|---|---|---|---|
| Plates read fully correctly | 50% | 84% | **88%** |
| Character error rate (CER) | 0.242 | 0.045 | **0.025** |
| Readings in a valid Tunisian format | 56% | 88% | **100%** |
| Wrong readings with a valid format | 6% | **4%** | 12% |
| Time per photo | 0.09 s | 0.56 s | **0.05 s** |
| Works offline | yes | no | **yes** |

Times: EasyOCR and CRNN on a Kaggle T4 GPU; Azure from a laptop (RTX 4060 for the detection) to the East US region, mostly network time, without the pause imposed by the free tier (20 calls per minute).

**Plate detector.** Measured on 142 test images.

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLO11n | 0.990 | 0.993 | 0.995 | 0.732 |

In short: detection is no longer the problem (the right plate is found on all 50 test photos), and a small CRNN trained on Tunisian plates reads far better than a general-purpose OCR and slightly better than a commercial cloud OCR, ten times faster and offline.

### Readers and image enhancement

| Reader | Enhancement | Exact match | CER | Time per photo |
|---|---|---|---|---|
| EasyOCR | no | 50% | 0.242 | 0.09 s |
| EasyOCR | yes | 42% | 0.247 | 1.25 s |
| **CRNN** | **no** | **88%** | **0.025** | **0.05 s** |
| CRNN | yes | 88% | 0.044 | 1.19 s |
| Azure AI Vision | no | 84% | 0.045 | 0.56 s |

- **The CRNN clearly beats EasyOCR.** On the 94 validation plate crops, the gap is even larger: 94.7% against 33%.
- **Azure AI Vision comes close to the CRNN** (84% against 88%), but it does not know the plate format: in 5 of its 8 errors it reads the Arabic word تونس as digits and merges it with the numbers (`158897260` for 158 تونس 7260). Its other errors are missing or extra digits.
- **The two readers fail on different plates.** Azure reads correctly 4 of the 6 plates that the CRNN gets wrong (3 of them tilted by 11° to 20°), and at least one of the two readers is right on 48 of the 50 photos. Both fail on 2 photos. Per-photo results: [`predictions_test50.csv`](evaluation/azure/predictions_test50.csv).
- **Image enhancement brings no gain** on these daytime photos and is about 25 times slower. It stays available for dark photos (setting "Photo difficile" in the web app), but it is off by default.

Effect of the enhancement on a dark, a normal and a bright photo, with their histograms:

![Image enhancement before and after](figures/pipeline/enhancement_before_after.png)

### Plate preprocessing

An ablation study changes one preprocessing step at a time; the plate box is the same for every row, only the image given to the reader changes.

| Image given to the reader | EasyOCR exact | EasyOCR CER | CRNN exact | CRNN CER |
|---|---|---|---|---|
| grey plate, no processing | 22% | 0.304 | **88%** | 0.025 |
| CLAHE | 44% | 0.221 | **88%** | **0.018** |
| deskew | 24% | 0.287 | 86% | 0.037 |
| deskew + CLAHE | **48%** | 0.232 | 82% | 0.050 |
| deskew + CLAHE + bilateral filter | **48%** | 0.239 | 82% | 0.050 |
| binarization (Otsu) | 22% | 0.374 | 6% | 0.670 |

Preprocessing doubles the EasyOCR score but does not help the CRNN, which was trained on raw grey plates and reads that kind of image best. A second ablation on the crop margin shows that a margin of 2% to 5% reaches 94% exact match, against 88% with the current 8% ([`margin_ablation.csv`](evaluation/final/margin_ablation.csv)).

### Failures

The right plate is found on all 50 photos, so every error comes from the reading step. The CRNN fails on 6 photos, each time by a single digit (wrong or missing), and 5 of these plates are tilted by 11° to 20°. These wrong readings keep a valid format, so the validation step cannot catch them.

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

### Requirements

- Python 3.12 (installed automatically by [uv](https://docs.astral.sh/uv/) if needed)
- Optional: an NVIDIA GPU with a recent driver. Everything runs on the CPU; the GPU is used automatically when PyTorch can see it.
- About 7 GB of disk space with the GPU version of PyTorch (CUDA libraries included); much less with the CPU version.

The trained models are already in [`models/`](models/). The vehicle model (`yolo11s.pt`, 19 MB) is downloaded automatically into `models/` the first time the models are loaded.

### Installation (uv)

The project uses [uv](https://docs.astral.sh/uv/) and `pyproject.toml`. Dependencies are split into install profiles so the web app does not install Jupyter, and training does not install FastAPI:

| Command | Installs |
|---|---|
| `uv sync` | inference only: OpenCV, PyTorch, Ultralytics, pandas |
| `uv sync --extra app` | inference + FastAPI server + EasyOCR |
| `uv sync --extra training` | inference + matplotlib, Jupyter, EasyOCR |
| `uv sync --extra all` | everything, including the optional Azure reader |

```bash
git clone https://github.com/Chaksterr/LAPI-Tunisie.git
cd LAPI-Tunisie

# choose one
uv sync                    # inference / CLI
uv sync --extra app        # web application
uv sync --extra training   # notebooks and training

# optional: activate the environment created by uv
source .venv/bin/activate
```

Run commands through uv, without activating the environment. Repeat the extra on `uv run`, so uv installs it if the environment was synced for another profile:

```bash
uv run --extra app uvicorn web.server:app --port 8000
uv run python anpr.py data/videos/extrait.mp4 --stride 3
```

For the notebooks: `uv run --extra training jupyter lab`. For the app with Azure: `uv run --extra app --extra azure uvicorn web.server:app --port 8000`.

Check the installation; the last value is `True` when the GPU is used:

```bash
uv run python -c "import torch, anpr; print(torch.__version__, anpr.DEVICE, torch.cuda.is_available())"
```

PyTorch is resolved from PyPI by default. For a CPU-only or specific CUDA build, install PyTorch with uv's PyTorch index after syncing:

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu      # CPU only
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130    # NVIDIA GPU (CUDA 13)
```

After replacing PyTorch manually, use `uv run --no-sync ...` (or activate `.venv`) so uv does not restore the PyPI build.

If the GPU download stops with a timeout (the CUDA packages are large), run the same command again with a longer timeout: `UV_HTTP_TIMEOUT=900 uv pip install ...`. Packages already downloaded are kept in the cache.

**Google Colab.** Colab does not use `pyproject.toml` here; keep using the flat [`requirements.txt`](requirements.txt) with `pip install -r requirements.txt`, or the `%pip install` cells already present in the notebooks.

### Optional: the Azure reader

The Azure AI Vision reader (`ocr="azure"`, and "Cloud (Azure)" in the web app settings, photos only) needs an Azure *Computer Vision* resource; the free F0 tier gives 5,000 calls per month. Copy [`.env.example`](.env.example) to `.env` and fill in the endpoint and key shown in the Azure portal under *Keys and Endpoint*. The `.env` file is ignored by git.

### Use the module in Python

```python
import anpr

anpr.load_models("models/plate_detector.pt", "models/crnn.pth", "models/yolo11s.pt",
                 use_easyocr=False)                 # True to also load the EasyOCR baseline

# a photo
img, _ = anpr.load_image("photo.jpg")
scene, vehicles, results = anpr.run_image(img, ocr="crnn")
print(anpr.main_plate(results)["text"])          # 263 تونس 7597

# a video
out = anpr.run_video("clip.mp4", out_video="clip_annote.mp4", out_csv="clip.csv", stride=3)
print([v["plate"] for v in out["vehicles"] if v["status"] == "acceptée"])
```

### Hugging Face

The two trained models are also on the Hugging Face Hub:
[`Chakster/lapi-tunisie-plate-detector`](https://huggingface.co/Chakster/lapi-tunisie-plate-detector) (YOLO11n) and
[`Chakster/lapi-tunisie-crnn`](https://huggingface.co/Chakster/lapi-tunisie-crnn) (CRNN).

```python
from huggingface_hub import hf_hub_download
import anpr

anpr.load_models(hf_hub_download("Chakster/lapi-tunisie-plate-detector", "plate_detector.pt"),
                 hf_hub_download("Chakster/lapi-tunisie-crnn", "crnn.pth"), use_easyocr=False)
```

### Notebooks

They run on Kaggle (T4 GPU), in the order of their number. On Kaggle, they keep their names without the number (for example `anpr-pipeline`), which is how they refer to each other. Their results are already saved in [`evaluation/`](evaluation/) and [`figures/`](figures/), so they do not need to be run again to use the project.

To open them locally with the training dependencies: `uv sync --extra training`, then `uv run jupyter lab`.

| Notebook | Content |
|---|---|
| [`01-anpr-data-exploration`](notebooks/01-anpr-data-exploration.ipynb) | exploration of the two datasets |
| [`02-anpr-plate-detector-training`](notebooks/02-anpr-plate-detector-training.ipynb) | training and testing of the plate detector |
| [`03-anpr-crnn-ocr-training`](notebooks/03-anpr-crnn-ocr-training.ipynb) | training of the CRNN |
| [`04-anpr-pipeline`](notebooks/04-anpr-pipeline.ipynb) | assembly of the six steps, comparison with and without enhancement |
| [`05-anpr-evaluation`](notebooks/05-anpr-evaluation.ipynb) | full evaluation and failure analysis |

---

## 9. MLOps

The [`mlops/`](mlops/) folder turns the notebooks into a repeatable cycle: every model is measured the same way, compared with the one in production, and replaced only if it is better. It is a separate uv project with its own environment; it imports [`anpr.py`](anpr.py) and [`web/server.py`](web/server.py) and reads [`models/`](models/), but never modifies them, so the demo above keeps working as it is.

![MLOps cycle](figures/mlops/mlops_architecture.svg)

| Step | File in `mlops/` | Tool |
|---|---|---|
| Settings | `params.yaml`: training settings, pipeline settings, gate thresholds | |
| Prepare | `pipeline/prepare_data.py`: Pascal VOC to YOLO, duplicates removed, train / val / test split | |
| Train | `pipeline/train_detector.py` (YOLO11n), `pipeline/train_crnn.py` (CRNN) | local GPU + MLflow |
| Test | `pipeline/evaluate.py`: full pipeline on the 50 test photos | MLflow |
| Quality gate | `pipeline/gate.py`: exact match ≥ 88%, CER ≤ 0.03, and better than the current champion | |
| Champion | `pipeline/register.py`: models published with the `champion` tag | Hugging Face Hub |
| Public app | `pipeline/export_onnx.py` (champion models to ONNX) and `space-static/`: the photo pipeline rewritten in JavaScript | Hugging Face Space (static), ONNX Runtime Web |
| Server app | `serving/app.py`: the web app above, plus `/health`, loading the `champion` models | FastAPI |
| Monitor | latency, confidence, invalid-format rate, plates not found (server app) | Datadog |
| Automate | [`.github/workflows/mlops.yml`](.github/workflows/mlops.yml): lint, tests; manual deploy of the static Space | GitHub Actions |

**Try it online: [huggingface.co/spaces/Chakster/lapi-tunisie](https://huggingface.co/spaces/Chakster/lapi-tunisie).** The three models run in the visitor's browser with ONNX Runtime Web, so the photo is never sent to a server, and the Space is free to host. On the 50 test photos, this browser version reads **90%** of the plates fully right (CER 0.023), against 88% for the Python pipeline; it only reads the grey plate (no deskew fallback) and has no video mode.

**Setup.** From the `mlops/` folder: `uv sync`, then copy `.env.example` to `.env` and fill in the Hugging Face token (write access) and the Datadog API key and site. Every command below runs from `mlops/`.

**One cycle with the current models.**

```bash
uv run python pipeline/evaluate.py            # score on the 50 test photos, logged in MLflow
uv run python pipeline/gate.py                # accepted or rejected
uv run python pipeline/register.py            # dry run: shows what would be published
uv run python pipeline/register.py --yes      # publishes the models and moves the champion tag
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # runs at http://localhost:5000
```

**Retraining.** It needs the Zindi data in the folders named in `params.yaml`:

```bash
uv run python pipeline/prepare_data.py
uv run python pipeline/train_detector.py
uv run python pipeline/train_crnn.py
uv run python pipeline/evaluate.py --models-dir outputs/models
```

**The public app (static Space).**

```bash
uv run python pipeline/export_onnx.py                # champion models -> ONNX, checked against PyTorch
uv run python space-static/build.py --bench          # assembles outputs/space-static/ (+ local test bench)
uv run python -m http.server 8000 -d outputs/space-static   # http://localhost:8000, bench at /bench/bench.html
uv run python space-static/build.py --push --yes     # publishes the Space (without the test photos)
```

**The server app.** `uv run uvicorn serving.app:app --port 7860` runs it locally (add `LAPI_MODEL_SOURCE=hub` to load the champion from the Hub). It is the full app, with the video mode, and it sends its metrics to Datadog.

**Monitoring.** The server app sends metrics straight to the Datadog API (no agent needed), with the tags `env`, `model_version` and `ocr`. The `lapi.plate.invalid_format` rate is the drift signal: if it rises, new kinds of photos (night, rain) are reaching the app. Plate text and images are never sent.

**Tests.** `uv run pytest -v` checks the plate rules, the gate decisions and the app.

> **What the cycle is for today.** Measuring, comparing and shipping models is useful now: for example, the margin ablation (94% with a 2–5% margin) can be tried by changing one line of `params.yaml`. The monitoring and retraining half is ready, but it will only matter once the app has real users and new labeled photos.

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
