# Pipeline, steps 1 to 3: enhancement, vehicles, plates

This file explains the first part of the notebook `anpr-pipeline`. It covers the first three steps of the project description: improve the image, find the vehicles, and find the plate inside each vehicle. Each section says what the code does, why, and what to look at in the results.

## Overview

```
image ──► 1. enhancement ──► 2. vehicle detection ──► 3. plate detection in each vehicle ──► plate boxes
          denoise                YOLO11s (COCO)           YOLO11n (your model)
          CLAHE                  car, motorcycle,         one plate per vehicle
          gamma                  bus, truck               fallback: whole image
```

Nothing is trained in this notebook. Both detectors are already trained: YOLO11s by Ultralytics on COCO, and YOLO11n by you in `anpr-plate-detector-training`.

| Section of the notebook | Content |
|---|---|
| 1. Setup | inputs, paths, helper functions, three example images |
| 2. Step 1 | noise reduction, contrast, brightness, the full enhancement, timing |
| 3. Step 2 | vehicle detection, threshold test, effect of the enhancement |
| 4. Step 3 | plate in each vehicle, evaluation on the 142 test images, failure cases |
| 5. Summary | table of methods and settings |

## 1. Setup

### Inputs

| Input | Why |
|---|---|
| "Labeled licence plates dataset" | the 142 test images and their labelled plate boxes |
| "Notebook Output" of `anpr-plate-detector-training` | the file `plate_detector.pt` |

The path of `plate_detector.pt` is found with `glob`, so you do not need to type it. If the setup cell prints `Plate model: None`, the notebook output was not added.

No GPU is needed: the models only predict, which is fast on the CPU. Internet must be on, because `yolo11s.pt` is downloaded the first time.

### Helper functions

| Function | What it does | Why |
|---|---|---|
| `load_image` | reads an image and shrinks it so its longest side is at most 1280 px; returns the image and the scale factor | some photos are 3024 × 5376 px; denoising them takes very long, and the detectors resize to 640 px anyway |
| `read_box` | reads the labelled plate box from the XML file | to compare predictions with the truth |
| `iou` | overlap of two boxes, from 0 to 1 | a plate is counted as found if IoU ≥ 0.5 |
| `rgb` | converts BGR to RGB | OpenCV stores colours as BGR, matplotlib expects RGB; without it, red and blue are swapped |
| `brightness` | mean grey level of the image | to pick example images and to choose gamma |

The scale factor matters: if an image is shrunk by 0.5, its labelled box must be multiplied by 0.5 too, or the IoU is wrong.

### Example images

The cell sorts the test images by brightness and keeps three: the darkest, the median and the brightest. Every enhancement is shown on these three, because a correction that helps a dark image can damage a bright one.

## 2. Step 1: image enhancement

The project description lists three corrections: noise reduction, contrast correction, brightness correction. The notebook writes each one alone, shows its effect, then chains them.

### 2.1 Noise reduction: Non-Local Means

**Noise** is the random grain in an image: small variations of the pixel values that do not come from the scene. It comes from the camera sensor (stronger in low light) and from JPEG compression.

**Simple blur** (Gaussian blur) replaces each pixel with the average of its neighbours. It removes noise but also blurs the edges of the digits.

**Non-Local Means** (`fastNlMeansDenoisingColored`) works differently. For each pixel, it looks at the small patch around it (7 × 7 here), then searches a larger window (21 × 21) for patches that look similar. The pixel is replaced by an average of the centres of the similar patches. Because only similar patches are averaged, a pixel on the edge of a digit is averaged with other edge pixels, and the edge stays sharp.

| Parameter | Value | Meaning |
|---|---|---|
| `h` | 5 | strength; larger removes more noise but makes details soft |
| template window | 7 | size of the patch compared |
| search window | 21 | area searched for similar patches |

**What to look at:** the figure `denoise_strength.png` zooms on the plate of the dark image with `h` = 3, 5, 10. With 10, the digits start to look smooth and lose their edges. That is why 5 is used.

**Cost:** Non-Local Means is slow, because every pixel is compared with many patches. Section 2.5 measures it.

### 2.2 Contrast: histogram equalization and CLAHE

**The histogram** of a grey image counts how many pixels have each grey level, from 0 (black) to 255 (white). A dark image has its histogram packed on the left. A low-contrast image has its histogram packed in a narrow band.

**Global histogram equalization** (`equalizeHist`) moves the grey levels so the histogram covers the whole range 0–255. Dark details become visible. Its problem: it uses one histogram for the whole image. A large bright sky or white wall dominates the histogram, and the correction may make the car darker. It also amplifies noise in flat areas.

**CLAHE** (Contrast Limited Adaptive Histogram Equalization) fixes both problems:

- **Adaptive:** the image is cut into tiles (8 × 8 tiles here). Each tile is equalized with its own histogram, so a dark bumper and a bright sky get different corrections. The tiles are blended at their borders so no grid is visible.
- **Contrast limited:** before equalizing, each tile histogram is cut at a maximum height (`clipLimit`), and the cut part is spread over all levels. This limits how much the contrast can grow, so noise is not amplified.

| `clipLimit` | Effect |
|---|---|
| 1 | weak correction |
| 2 | used in the notebook: visible gain, little grain |
| 4 | strong correction, grain and halos start to appear |

**Why the L channel of LAB.** A colour image has three channels. Equalizing B, G and R separately changes their balance, so the colours change (a white car can turn bluish). The LAB colour space separates **L** (lightness) from **A** and **B** (colour). CLAHE is applied to L only, then the image is converted back to BGR: the contrast changes, the colours do not.

**What to look at:** the figure `clahe_vs_global.png` shows five versions of the dark image with their histograms. Global equalization spreads the histogram the most but can look harsh; CLAHE improves the dark areas more gently.

### 2.3 Brightness: gamma correction

The formula, with values between 0 and 1:

```
output = input ^ (1 / gamma)
```

| Gamma | Effect |
|---|---|
| 1 | no change |
| above 1 | brighter; dark pixels are lifted much more than bright ones |
| below 1 | darker |

Example with gamma = 2: a dark pixel at 0.1 becomes 0.1^0.5 = 0.32, a bright pixel at 0.9 becomes 0.95. The dark pixel gains a lot, the bright one almost nothing, and white is never cut.

**Choosing gamma automatically.** `choose_gamma` looks at the mean brightness `m` of the image:

- if `m` ≥ 100, gamma = 1: normal and bright images are not changed
- otherwise, gamma is the value that brings the mean to about 100: `gamma = log(m / 255) / log(100 / 255)`
- gamma is limited to 2, so very dark images do not look washed out

Example: an image with mean 50 gets gamma = log(0.196) / log(0.392) ≈ 1.74.

**Lookup table.** There are only 256 possible input values. The notebook computes the output for each of them once (a table of 256 numbers), and `cv2.LUT` replaces every pixel by looking it up in the table. This is much faster than computing a power for millions of pixels.

**What to look at:** the printed lines show, for the three examples, the brightness before, the gamma chosen and the brightness after. The normal and bright images should get gamma 1.00.

### 2.4 The full enhancement: `enhance_scene`

The order of the three corrections matters:

1. **Denoise first.** CLAHE and gamma increase the contrast, and they would also increase the grain. Removing the noise first avoids that.
2. **CLAHE second**, for the local contrast.
3. **Gamma last**, only if the image is still dark after CLAHE.

**What to look at:** the figure `enhancement_before_after.png` shows the three examples before and after, with their histograms. For the dark image, the histogram should move to the right and spread. For the bright image, the change should be small.

An enhanced image looks better to a human, but that does not prove it helps the detectors. YOLO was trained on normal photos, and it is often robust to light changes. Section 3.3 measures it.

### 2.5 Timing

The cell runs each correction three times on the normal image and prints the mean time. Denoising is expected to take most of the time. This matters for video: at 25 frames per second, each frame has 40 ms in total. If the denoising alone takes longer, it must be made weaker, done on a smaller image, or skipped on video.

## 3. Step 2: vehicle detection

### 3.1 The vehicle detector

**YOLO11s** is used without any training. It was trained on **COCO**, a dataset of 80 classes of everyday objects. Four COCO classes are vehicles:

| COCO number | Class |
|---|---|
| 2 | car |
| 3 | motorcycle |
| 5 | bus |
| 7 | truck |

`classes=[2, 3, 5, 7]` tells YOLO to keep only these four. People, traffic lights and other objects are ignored. This gives the classification asked by the project description ("voiture, camion, moto…").

The small model (`s`) is used instead of nano (`n`) because vehicles come in many shapes and the model must recognise them without any training on your data. It is still fast.

**Class-agnostic NMS.** After prediction, YOLO removes duplicate boxes with non-maximum suppression (NMS). By default, it does this separately for each class. So a pick-up can keep two boxes: one "car" and one "truck". With `agnostic_nms=True`, boxes are compared regardless of their class, and only the most confident one stays.

**Output.** `detect_vehicles` returns a list of dictionaries:

```python
{"box": [x1, y1, x2, y2], "cls": "car", "conf": 0.91}
```

`draw` draws vehicles in blue with their class and confidence, and plates in green.

### 3.2 Vehicles on test images

Eight random test images with the vehicle boxes. Look for:

- cars cut by the photo edge (close-ups) that are not detected
- background cars that are detected too (this is correct: they are vehicles)
- wrong classes, for example a van called "truck"

### 3.3 Threshold and enhancement

The table runs the detector on 30 test images with three thresholds (0.25, 0.4, 0.6), on the original and the enhanced images. For each case it gives the number of images with at least one vehicle, and the total number of vehicles.

How to read it:

- Every test image contains a vehicle, so "images with a vehicle" should be close to 30. Missing images are often close-ups where only the bumper is visible.
- If the total grows a lot when the threshold goes from 0.4 to 0.25, the extra boxes are mostly weak, uncertain ones.
- If the enhanced images do not give more vehicles than the original ones, the enhancement does not help the vehicle detector on this data. That is a valid result and must be reported honestly. It may still help the OCR later.

The value 0.4 is used in the pipeline. Change it only if this table clearly shows a better value.

## 4. Step 3: plate detection in each vehicle

### 4.1 The plate detector

`plate_detector.pt` is the YOLO11n model trained in the notebook `anpr-plate-detector-training`. `detect_plate` runs it on an image and keeps **only the most confident box**.

Why only one box: a vehicle has one plate. In the training notebook, the 12 false boxes were all on website buttons ("Next", "×"), and each time the real plate had a higher confidence. Keeping the best box removes them.

### 4.2 `find_plates`: the plate inside each vehicle

This is what the project description asks for step 3: "sur chaque région correspondant à un véhicule détecté, une deuxième détection est appliquée".

For each vehicle:

1. **Expand the box by 5 %** on each side (`expand`). The plate is often on the bumper, at the very bottom of the vehicle box; a tight box can cut it. The expanded box is limited to the image borders.
2. **Crop** the vehicle: `img[y1:y2, x1:x2]`. In NumPy, the rows (y) come first, then the columns (x).
3. **Detect the plate in the crop.** The crop is smaller than the image, so YOLO resizes it less, and the plate keeps more pixels.
4. **Convert the coordinates.** The plate box is given in the crop's coordinates, where (0, 0) is the top-left corner of the crop. To get the full image coordinates, add the corner of the crop:

```
x_image = x_crop + x1_vehicle
y_image = y_crop + y1_vehicle
```

Example: the vehicle crop starts at (400, 300), and the plate is found at (120, 250) in the crop. In the image, the plate is at (520, 550).

**Fallback.** If no plate is found in any vehicle, the plate detector runs on the whole image. This handles close-up photos, where the car is not detected because only the back of it is visible. Many images of this dataset are like that. The field `source` records `"vehicle"` or `"whole image"`.

**No duplicates.** If two vehicle boxes overlap (a car in front of another), the same plate can appear in both crops. A new plate that overlaps an already found plate (IoU > 0.5) is skipped.

**Why search inside the vehicle at all,** if the plate model already finds 142 of 142 plates on the whole image? The project description gives the reason: it "reduces the search zone and avoids wrong detections on other objects". You have a real example: the website buttons outside the car are never searched. It also links each plate to a vehicle and its class, which the video and the app need.

### 4.3 Result on test images

The same 8 images as in 3.2, now with the plates in green. The title says how each plate was found.

### 4.4 Evaluation on the 142 test images

For each test image, the cell records:

| Column | Meaning |
|---|---|
| `vehicles` | number of vehicles detected |
| `found` | a predicted plate has IoU ≥ 0.5 with the labelled plate |
| `source` | `vehicle`, `whole image` (fallback) or `missed` |
| `iou` | IoU of the best predicted plate |
| `extra` | number of other plate boxes in the image |
| `alone_found`, `alone_extra` | the same, for the plate detector alone on the whole image with all its boxes |
| `seconds` | time of steps 2 and 3 for this image |

The results are saved in `pipeline_day2_test.csv`.

The printed lines and the table answer four questions:

1. **How many images have no vehicle detected?** These are the close-ups.
2. **How many plates are found through a vehicle, and how many through the fallback?** This shows how often the two-step method of the PDF works on its own.
3. **Does the vehicle step lose plates?** Compare "plates found" in the two columns. If "vehicle then plate" finds fewer, some plates are outside the vehicle box or the crop is too tight.
4. **Does the vehicle step remove the false boxes?** Compare "extra boxes". The plate detector alone had 12 extra boxes. With the vehicle step, there should be fewer. Some extra boxes are normal when several cars are in the photo: their plates are real but not labelled.

`ENHANCE = False` by default, so the evaluation runs on the original images in about a minute. With `ENHANCE = True`, it runs on the enhanced images; this takes several minutes because of the denoising. The full comparison of the two is in the notebook `anpr-evaluation`.

### 4.5 Failure and fallback cases

Up to 8 images where the plate was missed or found only through the fallback, with the vehicle and plate boxes drawn. For each one, find the cause:

| What you see | Cause |
|---|---|
| no blue box | the vehicle is not detected: close-up, car cut by the photo edge, unusual angle |
| blue box, plate outside it | the vehicle box is too tight at the bottom; a larger margin would help |
| blue box around the plate, no green box inside | the plate detector misses it in the crop, while it finds it in the whole image |

These images and their causes go in the "Limits" or "Failure cases" part of the README.

## 5. Settings used

| Step | Method | Settings |
|---|---|---|
| 1. Enhancement | Non-Local Means, CLAHE on L of LAB, automatic gamma | `h = 5`, `clipLimit = 2`, 8 × 8 tiles, gamma 1 to 2 |
| 2. Vehicles | YOLO11s, COCO classes 2, 3, 5, 7 | `conf = 0.4`, class-agnostic NMS |
| 3. Plates | YOLO11n fine-tuned, inside each vehicle | 5 % margin, `conf = 0.25`, best box per vehicle, fallback on the whole image |
| All | images shrunk to 1280 px max | |

## Figures saved

| File | Content |
|---|---|
| `denoise_strength.png` | zoom on a plate with three denoising strengths |
| `clahe_vs_global.png` | global equalization against CLAHE, with histograms |
| `enhancement_before_after.png` | three images before and after, with histograms |
| `vehicles_test.png` | vehicle boxes on 8 test images |
| `pipeline_steps_1_3.png` | vehicles and plates on the same 8 images |
| `pipeline_fallback_cases.png` | missed and fallback cases |

They are in `/kaggle/working/figures/` and inside the notebook. Copy the ones you show in the README to `figures/pipeline/`.

## What to search

| Topic | Search terms |
|---|---|
| Noise | `image noise types Gaussian salt and pepper` · `Non-Local Means denoising explained` · `OpenCV fastNlMeansDenoisingColored` |
| Histogram | `image histogram explained` · `histogram equalization explained` · `CLAHE explained` · `OpenCV CLAHE tutorial` |
| Colour spaces | `LAB color space explained` · `why equalize only the L channel` · `BGR vs RGB OpenCV matplotlib` |
| Gamma | `gamma correction explained` · `OpenCV LUT gamma correction` |
| Vehicle detection | `COCO dataset classes list` · `Ultralytics predict classes argument` · `class agnostic NMS` |
| Two-stage pipeline | `cascade detection crop and detect` · `ANPR vehicle detection then license plate detection` · `NumPy image slicing crop` |

## Questions to check yourself

1. Why is the image shrunk to 1280 px before processing, and why must the labelled box be scaled too?
2. Why does Non-Local Means keep edges sharper than a Gaussian blur?
3. What is the difference between global equalization and CLAHE? What does `clipLimit` limit?
4. Why is CLAHE applied to the L channel of LAB and not to B, G and R?
5. An image has mean brightness 60. Is gamma above or below 1? Is the image brighter or darker after?
6. Why is denoising done before CLAHE and gamma?
7. Which COCO classes are kept, and with which numbers?
8. What problem does `agnostic_nms=True` solve?
9. A vehicle box starts at (300, 200). The plate is found at (50, 180, 150, 210) in the crop. Where is it in the image? (Answer: (350, 380, 450, 410).)
10. Why is a fallback on the whole image needed with this dataset?
11. The plate detector alone already finds 142 of 142 plates. Give two reasons to keep the vehicle step anyway.
12. An enhanced image looks better. Does that prove the enhancement improves the detection? How do you check it?
