<h1><img src="web/static/logo.svg" alt="" width="40" align="absmiddle">&nbsp;LAPI Tunisie</h1>

**LAPI** (*Lecture Automatique des Plaques d'Immatriculation*, known in English as ANPR) for Tunisian license plates. The system finds the vehicles in a photo or a video, locates their plates, straightens them, reads the characters with a CRNN trained for this project, and checks each reading against the Tunisian plate format. In a video, each vehicle is tracked from frame to frame and its plate is chosen by a vote over several readings.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CRNN-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11%20%2B%20ByteTrack-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-preprocessing-5C3EE8?logo=opencv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-web%20app-009688?logo=fastapi&logoColor=white)

<p align="center">
  <img src="figures/video/demo.gif" alt="Video mode: each vehicle is tracked, and its plate appears once enough readings agree" width="640">
</p>
<p align="center"><em>Video mode on a street in El Menzah (Tunis). Green: plate accepted after the vote (votes / valid readings). Orange "?": not enough readings yet.</em></p>

## Contents

1. [Architecture](#architecture)
2. [Data](#data)
3. [Image pipeline](#image-pipeline)
4. [Video mode](#video-mode)
5. [Models](#models)
6. [Evaluation](#evaluation)
7. [Web application](#web-application)
8. [Getting started](#getting-started)
9. [Repository structure](#repository-structure)
10. [Limitations](#limitations)
11. [Future work](#future-work)
12. [Credits](#credits)

---

## Architecture

![System architecture](figures/architecture/architecture.svg)

The same module, [`anpr.py`](anpr.py), is used everywhere: by the evaluation notebook, by the web application and by the command line. The photo mode runs the six steps once. The video mode samples the frames, runs the same steps on each vehicle, tracks the vehicles from frame to frame, and decides each plate by a vote.

---

## Data

| Dataset | Content | Used for |
|---|---|---|
| [Tunisian Licensed Plates](https://www.kaggle.com/datasets/achrafkhazri/labeled-licence-plates-dataset) (Kaggle) | 709 annotated photos (567 training, 142 test) | plate detector |
| Zindi *AI Hack Tunisia 2* | 900 annotated photos and 900 plate crops with their text | plate detector, CRNN |
| COCO | 80 classes, including vehicles | vehicle detector (pre-trained) |
| [`labels/test_labels.csv`](labels/test_labels.csv) | text of the 50 test photos, typed by hand | evaluation of the full system |
| YouTube, channel [ONLY RAW POV](https://www.youtube.com/channel/UClydLbAEvjeXdDsNNPljN_w) | three clips of driving in Tunis (see [Video](#video)) | test of the video mode |

The data stays on Kaggle, Zindi and YouTube; it is not in this repository. Two-line plates were left out of the CRNN training, because the CRNN reads a single line of text.

---

## Image pipeline

| Step | Method | Function in [`anpr.py`](anpr.py) |
|---|---|---|
| 1. Image enhancement | Non-Local Means denoising, CLAHE on the luminance channel, automatic gamma correction; off by default | `enhance_scene` |
| 2. Vehicle detection | YOLO11s pre-trained on COCO (car, motorcycle, bus, truck) | `detect_vehicles` |
| 3. Plate detection | YOLO11n trained on 1,404 Tunisian images; searched inside each vehicle, then in the whole image if nothing is found | `find_plates` |
| 4. Preprocessing | crop with a margin, 90° rotation if needed, deskew (Canny + Hough), CLAHE, Otsu thresholding | `preprocess_steps` |
| 5. Character reading | CRNN (CNN + BiLSTM) trained with the CTC loss; EasyOCR as the baseline | `read_crnn`, `read_easyocr` |
| 6. Validation | regular expressions for the Tunisian formats; a reading outside the format is marked uncertain | `validate` |

**Why two detectors?** Searching for the plate inside each vehicle links every plate to its vehicle and lets the system pick the main plate of the photo. It does not reduce the number of false boxes; its value is the vehicle-plate association, which the video mode also relies on.

![Example of the full pipeline on one photo](figures/pipeline/pipeline_example.png)

---

## Video mode

A video is a sequence of photos, but running the photo pipeline on each frame is not enough: the same car would produce dozens of separate results, and a single bad frame could give a wrong plate. The video mode ([`run_video`](anpr.py)) adds three things around the unchanged photo pipeline.

| Stage | What it does | Setting |
|---|---|---|
| **Frame sampling** | only one frame in N is analysed; the plate does not change between two close frames | `VIDEO_STRIDE = 3` |
| **Tracking** | YOLO11s with ByteTrack (`model.track`) gives each vehicle an ID that stays the same from frame to frame | ByteTrack, Ultralytics default settings |
| **Reading** | steps 3 to 6 on each tracked vehicle; vehicles are detected on the frame reduced to 1,280 pixels, plates are read on the full-resolution frame | plates smaller than 12 pixels are not read |
| **Vote** | for each vehicle, the valid reading with the highest sum of CRNN confidences wins | |
| **Acceptance** | the plate is displayed only if it has at least 3 identical readings with a mean confidence of at least 0.9; otherwise the vehicle shows "?" | `MIN_VOTES = 3`, `MIN_VOTE_CONF = 0.9` |
| **Early stop** | once a plate has 20 votes and at least 80% of the valid readings, it is no longer read, only tracked | `STOP_VOTES = 20`, `STOP_SHARE = 0.8` |

Each vehicle ends with one of three statuses:

| Status (in the CSV) | Meaning |
|---|---|
| `acceptée` (accepted) | the plate passed the acceptance rule and is displayed |
| `incertaine` (uncertain) | some readings have a valid format, but not enough; the best one is given in the `candidate` column |
| `illisible` (unreadable) | no reading in a valid format: the plate was too small, blurred or hidden |

**Output.** An annotated video (vehicle boxes, IDs, voted plates) and a CSV with one row per vehicle: `id`, `type`, `status`, `plate`, `label`, `candidate`, `votes`, `valid_readings`, `readings`, `conf`, `single_frame`, `single_frame_valid`, `first_s`, `last_s`, `frames`. The `single_frame` column keeps the reading made on the frame where the plate is largest, to compare the vote with a single reading.

---

## Models

| Model | Role | What it is | Trained by us? |
|---|---|---|---|
| **YOLO11s** | find the vehicles | an object detector: in one pass over the image, it predicts boxes and classes | no, COCO weights used as they are |
| **YOLO11n** | find the plate in each vehicle | the smallest version of the same detector, with a single class: *plate* | yes, fine-tuned on Tunisian plates |
| **CRNN** | read the characters | a CNN that extracts visual features, then a BiLSTM that reads them from left to right as a sequence | yes, trained from scratch |
| **ByteTrack** | follow each vehicle in a video | not a neural network: it links the boxes of two frames by their position and overlap | no learning needed |
| **EasyOCR** | baseline reader, for comparison | a general-purpose OCR, not specific to plates | no |

### Plate detector: YOLO11n

A light model (5.5 MB) fine-tuned from the COCO weights on 1,404 images (504 from Kaggle and 900 from Zindi). It reaches an mAP50 of 0.995 on the 142 test images.

Notebook: [`02-anpr-plate-detector-training`](notebooks/02-anpr-plate-detector-training.ipynb).

### Character reader: CRNN

The CRNN reads the whole plate at once, without cutting it into separate characters. The CTC loss lets it learn from the plate text alone, without knowing where each character is in the image.

| Element | Choice |
|---|---|
| Input | grayscale plate, 32 × 128 pixels, values in [-1, 1] |
| Convolutional part | 7 convolutions with batch normalization |
| Sequential part | 2 BiLSTM layers of 128 units |
| Output | 12 classes: the CTC blank, the digits 0 to 9, and `T` (for تونس) |
| Training | CTC loss, greedy decoding |
| Best model | epoch 91: 94.7% of the 94 validation plates fully correct, CER of 0.009 |

![CRNN training curves](figures/crnn-ocr/training_curves.png)

Notebook: [`03-anpr-crnn-ocr-training`](notebooks/03-anpr-crnn-ocr-training.ipynb).

---

## Evaluation

The photo pipeline is evaluated on the 50 hand-labeled test photos with two metrics: the share of plates read fully correctly (*exact match*) and the character error rate (CER: the Levenshtein distance divided by the length of the true text). Every table below comes from a CSV file in [`evaluation/`](evaluation/), produced by the [`05-anpr-evaluation`](notebooks/05-anpr-evaluation.ipynb) notebook.

### Summary

**Full system on photos.** Measured on the 50 test photos, never seen during training.

| | EasyOCR (baseline) | **Trained CRNN** |
|---|---|---|
| Plates read fully correctly | 50% | **88%** |
| Character error rate (CER) | 0.242 | **0.025** |
| Readings in a valid Tunisian format | 56% | **100%** |
| Time per photo (Kaggle T4 GPU) | 0.09 s | **0.05 s** |

**Plate detector.** Measured on 142 test images.

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLO11n | 0.990 | 0.993 | 0.995 | 0.732 |

**Video mode.** On a 41-second clip of city traffic in 1080p at 60 frames per second, analysing one frame in three, the system reads 20 plates in 42 seconds on a laptop GPU (RTX 4060), which is close to real time (details in [Video](#video) below).

In short: detection is no longer the problem (the right plate is found on all 50 test photos), a CRNN trained on Tunisian plates reads far better than a general-purpose OCR, and in a video the vote replaces a single reading by the agreement of several.

### Readers and image enhancement

| Reader | Enhancement | Exact match | CER | Time per photo |
|---|---|---|---|---|
| EasyOCR | no | 50% | 0.242 | 0.09 s |
| EasyOCR | yes | 42% | 0.247 | 1.25 s |
| **CRNN** | **no** | **88%** | **0.025** | **0.05 s** |
| CRNN | yes | 88% | 0.044 | 1.19 s |

- **The CRNN clearly beats EasyOCR.** On the 94 validation plate crops, the gap is even larger: 94.7% against 33%.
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

### Video

Three clips filmed from a car in Tunis, in 1080p at 60 frames per second, analysed with one frame in three on a laptop RTX 4060:

| Clip | Duration | Analysed frames | Time | Speed | Track IDs | Accepted | Uncertain | Unreadable |
|---|---|---|---|---|---|---|---|---|
| City street, El Menzah ([source](https://www.youtube.com/watch?v=_8f8BOJI-SA), 1:08 to 1:49) | 41 s | 820 | 42 s | 19.5 frames/s | 65 | 20 | 22 | 23 |
| Dense traffic, El Ghazela ([source](https://www.youtube.com/watch?v=X1AKTYbpMTE), 0:55 to 3:00) | 125 s | 2,498 | 196 s | 12.8 frames/s | 453 | 97 | 119 | 237 |
| Fast road ([source](https://www.youtube.com/watch?v=2nmslFFIvYc), 19:55 to 20:55) | 60 s | 1,199 | 79 s | 15.2 frames/s | 243 | 11 | 21 | 211 |

- **Speed:** close to real time on the first clip; slower when many vehicles are in view.
- **Vote:** for 47% of the accepted plates, the vote gives a different plate than a single frame would.
- **Distance:** far plates stay unreadable, so the fast road gives only 11 plates.
- **Tracking:** some vehicles get two IDs, so there are more IDs than real vehicles.
- **Accuracy:** not measured yet, because the clips have no hand-labeled plates.

---

## Web application

The application ([`web/`](web/)) is built with FastAPI, HTML, CSS and JavaScript (Tailwind). It runs on a PC with or without a GPU, sends no data outside, and works offline once installed. Its interface is in French.

| Tab | Role |
|---|---|
| **Contrôle** (check), mode **Photo** | drop a photo, see the plate read, its status and the check record; correct, copy or print the result |
| **Contrôle** (check), mode **Vidéo** | drop a video (up to 5 minutes), follow the progress, watch the annotated video and browse the table of vehicles; click a time to jump to a vehicle |
| **Registre** (register) | history of the checks stored in the browser, in two parts: photos and videos, each with a search and a CSV export |
| **Fonctionnement** (how it works) | the pipeline step by step, with the intermediate images of the last photo analysed |

The **Réglages** (settings) panel sets the photo conditions (enhancement for difficult photos), the detection sensitivity, the reader (CRNN or EasyOCR) and the animations. A light and a dark theme are available.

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

## Getting started

### Requirements

- Python 3.12 (installed automatically by [uv](https://docs.astral.sh/uv/) if needed)
- Optional: an NVIDIA GPU with a recent driver. Everything runs on the CPU; the GPU is used automatically when PyTorch can see it.
- About 7 GB of disk space with the GPU version of PyTorch (CUDA libraries included); much less with the CPU version.

The trained models are already in [`models/`](models/). The vehicle model (`yolo11s.pt`, 19 MB) is downloaded automatically into `models/` the first time the models are loaded.

### Installation

```bash
git clone https://github.com/Chaksterr/LAPI-Tunisie.git
cd LAPI-Tunisie

uv venv --python 3.12
source .venv/bin/activate

# PyTorch: choose ONE of the two lines
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu      # CPU only
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130    # NVIDIA GPU (CUDA 13)

uv pip install -r requirements.txt
```

Check the installation; the last value is `True` when the GPU is used:

```bash
python -c "import torch, anpr; print(torch.__version__, anpr.DEVICE, torch.cuda.is_available())"
```

If the GPU download stops with a timeout (the CUDA packages are large), run the same command again with a longer timeout: `UV_HTTP_TIMEOUT=900 uv pip install ...`. Packages already downloaded are kept in the cache.

### Run the web application

```bash
uvicorn web.server:app --port 8000
```

Then open [http://localhost:8000](http://localhost:8000). Each page has a direct link: `/#photo`, `/#video`, `/#registre`, `/#registre-videos` and `/#fonctionnement`. Stop the server with `Ctrl + C`.

### Process a video from the command line

```bash
python anpr.py path/to/clip.mp4 --stride 3
```

This writes `clip_annote.mp4` (the annotated video) and `clip.csv` (one row per vehicle) next to the video; `--out <folder>` writes them elsewhere. A lower `--stride` analyses more frames: it is slower but misses fewer fast vehicles.

To get a test clip from YouTube, [yt-dlp](https://github.com/yt-dlp/yt-dlp) and [ffmpeg](https://ffmpeg.org/) can download only one segment:

```bash
uv pip install yt-dlp          # ffmpeg: sudo apt install ffmpeg
yt-dlp --no-playlist -f "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]" \
  --merge-output-format mp4 --download-sections "*00:01:08-00:01:49" --force-keyframes-at-cuts \
  -o "data/videos/clip.mp4" "https://www.youtube.com/watch?v=_8f8BOJI-SA"
```

The `data/` folder is ignored by git.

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

### Notebooks

They run on Kaggle (T4 GPU), in the order of their number. On Kaggle, they keep their names without the number (for example `anpr-pipeline`), which is how they refer to each other. Their results are already saved in [`evaluation/`](evaluation/) and [`figures/`](figures/), so they do not need to be run again to use the project.

| Notebook | Content |
|---|---|
| [`01-anpr-data-exploration`](notebooks/01-anpr-data-exploration.ipynb) | exploration of the two datasets |
| [`02-anpr-plate-detector-training`](notebooks/02-anpr-plate-detector-training.ipynb) | training and testing of the plate detector |
| [`03-anpr-crnn-ocr-training`](notebooks/03-anpr-crnn-ocr-training.ipynb) | training of the CRNN |
| [`04-anpr-pipeline`](notebooks/04-anpr-pipeline.ipynb) | assembly of the six steps, comparison with and without enhancement |
| [`05-anpr-evaluation`](notebooks/05-anpr-evaluation.ipynb) | full evaluation and failure analysis |

---

## Repository structure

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
│   └── final/              reader comparison, ablations, failures
├── figures/
│   ├── architecture/       system architecture diagram (SVG)
│   ├── app/                screenshots of the web application
│   ├── video/              animated demo of the video mode
│   └── ...                 notebook figures, sorted by step
├── labels/                 text of the 50 hand-labeled test photos
├── docs/                   pipeline steps 1 to 3 explained
├── data/                   not versioned: local video clips and results of the web application
└── requirements.txt
```

---

## Limitations

- The photo data is almost all daytime, without rain, with parked cars.
- Only standard one-line plates are read (no NT plates, rental plates or two-line plates).
- CRNN errors keep a valid format, so a visual check is still needed.
- The photo evaluation covers only 50 photos; the CRNN validation score varies from 90.4% to 94.7% from one training run to another.
- In video, far plates stay unreadable, the tracker sometimes splits one vehicle into two IDs, and the accuracy of the voted plates is not yet measured.

---

## Future work

| Area | Planned work |
|---|---|
| **Video evaluation** | label the true plates of the test clips, then measure the share of correct plates with the vote and with a single frame |
| **Tracking** | merge two IDs that carry the same plate, and ignore parked vehicles |
| **Tilted plates** | a more robust deskew, or CRNN training with rotations; tilt is the cause of 5 failures out of 6 |
| **Crop margin** | adopt the 2% to 5% margin, which reaches 94% exact match in the ablation, after a check on more photos |
| **Other formats** | two-line plates, NT plates and rental plates |
| **Hard conditions** | night photos, rain and moving vehicles, to measure the real value of image enhancement |

---

## Credits

- Plate detection data: [Tunisian Licensed Plates](https://www.kaggle.com/datasets/achrafkhazri/labeled-licence-plates-dataset) (Kaggle) and Zindi *AI Hack Tunisia 2*.
- Test videos: [ONLY RAW POV](https://www.youtube.com/channel/UClydLbAEvjeXdDsNNPljN_w) on YouTube: *El Menzah to L'Aouina, Tunis Driving Tour in 4K UHD POV*; *El Ghazela Traffic to Centre Urbain Nord, Tunis POV Drive 4K*; *A Summer Drive Through Tunis, Rades, Lake & Ariana POV, 4K60 HDR*. The clips are used for testing only and are not redistributed.
- Libraries: [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) and ByteTrack, [PyTorch](https://pytorch.org/), [OpenCV](https://opencv.org/), [EasyOCR](https://github.com/JaidedAI/EasyOCR), [FastAPI](https://fastapi.tiangolo.com/), [Tailwind CSS](https://tailwindcss.com/), [IBM Plex](https://github.com/IBM/plex) fonts.

## Authors

**Mohamed Ali Djemal** and **Ahmed Chakcha**

Course: Computer Vision · Faculty of Sciences of Sfax
