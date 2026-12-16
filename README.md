# VoxCash

**Offline banknote recognition with voice output for visually impaired users.**
Hold a Macedonian banknote in front of the camera, and VoxCash says its value out loud and keeps a running total.

ECS-609 Introduction to Artificial Intelligence · South East European University · 2026/2027
Esra Latifi · Prof. Azir Aliu

![Live prototype recognizing a folded 10 denar note](docs/images/live_10_folded.png)

---

## Contents

1. [The project](#1-the-project)
2. [Technologies](#2-technologies)
3. [Repository structure](#3-repository-structure)
4. [Development log: what I tried, what worked, what did not](#4-development-log)
5. [Summary of results](#5-summary-of-results)
6. [How to run](#6-how-to-run)
7. [Data](#7-data)
8. [Next steps](#8-next-steps)

---

## 1. The project

Visually impaired people cannot reliably tell Macedonian banknotes apart by touch, so they depend on other people for everyday cash payments.
VoxCash recognizes the note from the camera with an on-device AI model and announces its value, without internet.

| | |
|---|---|
| **Scope** | 7 current paper notes: 10, 50, 100, 200, 500, 1000, 2000 denars, front and back |
| **AI component** | Image classifier: MobileNetV3Small with transfer learning, converted to TensorFlow Lite |
| **Classes** | 15 planned: 7 notes × front/back + "no bill" (hands, tables, wallets, coins, other objects) |
| **Non-AI baseline** | Hand-written rules on brightness, blur, colour saturation and dominant colour |
| **Main software** | Camera, image checks, counting logic (each note counted once), running total, undo/reset, voice |
| **Out of scope** | Coins, several notes at once, other currencies, cloud processing |

## 2. Technologies

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Model and training | TensorFlow / Keras, MobileNetV3Small (ImageNet weights), Google Colab (GPU) |
| On-device model | TensorFlow Lite (float32 and quantized) |
| Compared models | EfficientNetB0 (Keras), YOLO11n-cls (Ultralytics) |
| Images and camera | OpenCV, Pillow |
| Data and metrics | NumPy, pandas, scikit-learn (confusion matrix, classification report), matplotlib |
| Databases | SQLite (baseline data model, grid square index) |
| Voice | Windows built-in speech (System.Speech) |
| Tools | VS Code, Git and GitHub, Google Drive |
| Planned | Flutter for the phone app |

## 3. Repository structure

```
VoxCash/
├── prototype/
│   └── voxcash_live.py        live webcam demo (model + counting + voice)
├── models/
│   └── voxcash_pilot.tflite   pilot model, quantized, 1.1 MB (10 den, 100 den, no bill)
├── baseline/                  Week 2: non-AI baseline on synthetic data
│   ├── schema.sql             SQLite data model (4 tables)
│   ├── data_dictionary.csv    every field explained
│   ├── generate_data.py       synthetic dataset generator
│   ├── baseline.py            rules + counting logic + database
│   ├── run_tests.py           14 test cases
│   └── data/                  synthetic frames and sessions
├── notebooks/                 Google Colab experiments
│   ├── VoxCash_Algorithm_Comparison.ipynb
│   ├── VoxCash_Pilot_MobileNet.ipynb
│   └── VoxCash_Grid_Experiment.ipynb
├── results/                   outputs of every experiment (tables and charts)
│   ├── baseline/  pilot/  grid/
├── docs/
│   ├── images/                screenshots
│   └── reports/               weekly reports and presentations
├── requirements.txt
└── README.md
```

---

## 4. Development log

### Step 1. Choosing the model: algorithm comparison
**Notebook:** [`notebooks/VoxCash_Algorithm_Comparison.ipynb`](notebooks/VoxCash_Algorithm_Comparison.ipynb)

Before filming my own data, I compared three image classifiers on a public dataset of Indian banknotes (7 classes) to choose a model.

**First run** (60 photos per class):

| Model | Test accuracy | Model size | Time per image |
|---|---|---|---|
| MobileNetV3Small | 68.3% | 4.4 MB | 0.5 ms |
| EfficientNetB0 | 66.7% | 17.1 MB | 1.3 ms |
| YOLO11n-cls | 88.9% | 3.2 MB | 3.7 ms |

In this small first run YOLO looked best. I then rebuilt the dataset bigger and fairer, splitting by original photo so near-identical images could not appear in both training and test. In that rerun all three models reached about **93%** test accuracy (the training outputs of the rerun are not saved in the notebook).

**Decision:** MobileNetV3Small. All three were equally accurate on fair data, and MobileNetV3Small is designed for phones and converts cleanly to TensorFlow Lite. YOLO11n-cls is kept as a backup.

### Step 2. Non-AI baseline (Week 2)
**Code:** [`baseline/`](baseline/) · **Report:** [`docs/reports/EsraLatifi_Week2_Report.pdf`](docs/reports/EsraLatifi_Week2_Report.pdf)

A complete version of VoxCash without AI, on synthetic data, so every result can be checked by hand:

- **Data model:** SQLite database with 4 tables (denominations, sessions, frames, scan events) and a data dictionary.
- **Synthetic data:** 289 frames in 8 scripted sessions, each frame described by brightness, blur, hue and saturation. Includes deliberate duplicates and missing values.
- **Rules:** too dark gives "I need more light", too blurry gives "Hold the bill steady", the colour band decides the note.
- **Counting logic:** a note is counted after 5 confident frames in a row, only once, and again only after it leaves the camera. This same logic runs in the live prototype today.

**Result:** 14 of 14 test cases passed (normal use, missing and zero data, duplicates, flipping a note, undo).

![Baseline tests](results/baseline/03_test_results.png)

### Step 3. Pilot test on real denar notes
**Notebook:** [`notebooks/VoxCash_Pilot_MobileNet.ipynb`](notebooks/VoxCash_Pilot_MobileNet.ipynb) · **Results:** [`results/pilot/`](results/pilot/)

Feedback after the comparison was to test MobileNet on one or two real notes first. I took 120 photos with my phone:

| Class | Training photos | Test photos |
|---|---|---|
| 10 denars | 30 | 10 |
| 100 denars | 30 | 10 |
| No bill (hands, tables, wallet, coin, fruit, remote) | 30 | 10 |

Test photos were taken in a different place and never used for training. Both methods were tested on the same 30 photos:

| Method | Test accuracy |
|---|---|
| Rule-based baseline (colour) | 53.3% (16/30) |
| **MobileNetV3Small** | **83.3% (25/30)** |

![Confusion matrices: MobileNet vs baseline](results/pilot/confusion_matrices.png)

**What I learned:** the colour rules failed because they measure the colour of the middle of the photo, which includes the hand, the table and the room light. The 100 is greyish, so its measured colour came mostly from the background, and all photos ended up with almost the same beige colour. MobileNet looks at shapes and details, so it does not have this problem. Its mistakes were mostly folded or bent notes.

### Step 4. TensorFlow Lite and quantization

To run on a phone, the model was converted to TensorFlow Lite. Quantization stores the model's weights as 8-bit numbers instead of 32-bit numbers.

| Version | Size | Test accuracy |
|---|---|---|
| TFLite float32 | 3.6 MB | 83.3% |
| **TFLite quantized** | **1.1 MB** | **80.0%** |

About 70% smaller for the cost of one test photo. The quantized model is the one in [`models/`](models/). It was slower on the Colab CPU (5.4 ms vs 3.5 ms), which is expected: quantized models are optimized for phone processors, so speed must be measured on the phone.

### Step 5. Grid experiment
**Notebook:** [`notebooks/VoxCash_Grid_Experiment.ipynb`](notebooks/VoxCash_Grid_Experiment.ipynb) · **Results:** [`results/grid/`](results/grid/)

Feedback: divide each note into a grid and train on the squares, so a note can be recognized from any visible part (for example when fingers cover it or it is folded).

![How the grid works](docs/images/grid_explained.png)

How it works: every photo is cut into a grid, every square gets the label of its photo, and every photo and square is recorded in a SQLite database ([`results/grid/voxcash_tiles.db`](results/grid/voxcash_tiles.db)). MobileNet is trained on the squares. On a new photo, all squares are classified and **vote**. All squares of one photo always stay in the same split (training or test).

Tested on the same 30 pilot test photos:

| Grid | Squares per photo | Correct photos | Accuracy |
|---|---|---|---|
| 1×1 (whole photo) | 1 | 18/30 | 60.0% |
| 2×2 | 4 | 27/30 | **90.0%** |
| 3×3 | 9 | 19/30 | 63.3% |
| 4×4 | 16 | 15/30 | 50.0% |

![Grid accuracy](results/grid/grid_accuracy.png)
![Grid confusion matrices](results/grid/grid_confusion.png)

**What I learned:** the grid works when each square still contains part of the note. In the pilot photos the note fills only part of the image, so with 4×4 most squares show only the table or the hand. Those squares vote "no bill" and outvote the note (6 of 10 tens and 7 of 10 hundreds were lost this way).
These are single runs on a small dataset, so the exact numbers vary between runs (1×1 reached 83% in the pilot and 60% here).

**Decision:** use the **4×4 grid**, with the full dataset filmed **close up so the note fills the frame**, so every square shows part of the note.

### Step 6. Live prototype
**Code:** [`prototype/voxcash_live.py`](prototype/voxcash_live.py)

The first working prototype, in VS Code on a laptop webcam:

1. OpenCV reads the webcam. A box shows where to hold the note.
2. Every 3rd frame, the area inside the box is resized to 224 × 224 and classified by the quantized TFLite model (about 9 ms).
3. The counting logic from the Week 2 baseline decides when to announce: 5 confident checks in a row, counted once.
4. The value and the running total are spoken. Keys: SPACE total, U undo, R reset, Q quit.

| | |
|---|---|
| ![10 denars recognized](docs/images/live_10.png) | ![Folded 10 recognized at 91%](docs/images/live_10_folded.png) |
| ![10 denars at an angle](docs/images/live_10_folded_side.png) | ![10 denars in hand](docs/images/live_10_in_hand.png) |

**What I learned:**
- The 10 is recognized reliably, including folded (91% confidence) and held in the hand.
- The 100 is harder, and a plain white wall is sometimes classified as a 100. The model learned from phone photos taken on tables and never saw a plain wall as "no bill", and the pale grey 100 looks similar to a wall through a webcam. This is **domain shift**: the training images and the real use situation differ.
- Temporary fix: the 100 needs 80% confidence before it is counted (the 10 needs 60%), until the model is retrained.

---

## 5. Summary of results

| Experiment | Tried | Result | Decision |
|---|---|---|---|
| Algorithm comparison | MobileNetV3Small, EfficientNetB0, YOLO11n-cls | All about 93% on fair data | MobileNetV3Small (smallest, made for phones) |
| Non-AI baseline, synthetic data | Rules + counting logic | 14/14 tests passed | Counting logic reused in the prototype |
| Baseline on real photos | Colour rules | 53% | Colour alone is not enough |
| MobileNet on real photos | Transfer learning | 83% | AI clearly needed |
| Quantization | float32 vs 8-bit | 3.6 MB to 1.1 MB, 83% to 80% | Use the quantized model |
| Grid | 1×1, 2×2, 3×3, 4×4 | 2×2 best (90%), 4×4 weak (50%) on pilot photos | 4×4 with close-up filming |
| Live prototype | Webcam + TFLite + voice | 10 reliable, 100 weaker | Retrain with camera-matched data and plain backgrounds |

## 6. How to run

Python 3.10 to 3.14 (TensorFlow does not support newer versions yet). On Windows with several Python versions, use `py -3.12`.

```
py -3.12 -m pip install -r requirements.txt
```

**Live webcam prototype** (from the repository folder):
```
py -3.12 prototype/voxcash_live.py
py -3.12 prototype/voxcash_live.py --image photo.jpg    classify one photo, no camera
```
The pilot model only knows 10 denars, 100 denars and "no bill".

**Week 2 baseline** (standard library only, no extra packages):
```
cd baseline
py -3.12 generate_data.py
py -3.12 baseline.py
py -3.12 run_tests.py
```

**Notebooks:** open them in Google Colab (File > Upload notebook) and choose Runtime > Run all. They read the photos from Google Drive.

## 7. Data

Photos and videos are **not stored in this repository**. They are kept in Google Drive:

```
VoxCash_pilot/
├── train/   10/  100/  no_bill/     30 photos each
├── test/    10/  100/  no_bill/     10 photos each, taken in a different place
├── results/       pilot results
└── results_grid/  grid results
```

Images are kept as files in folders, the format TensorFlow reads directly. Information about each image (label, split, grid square) is stored in SQLite.

## 8. Next steps

1. Film all 7 notes, front and back, **close up so the note fills the frame**, in 5 conditions: normal light, low light, angled, fingers covering, folded or crumpled.
2. Add plain walls and more backgrounds to the "no bill" class.
3. Record with the camera the app will use, to avoid domain shift.
4. Cut every frame into the 4×4 grid and retrain MobileNetV3Small on all 15 classes.
5. Test on a separate day with new backgrounds.
6. Port the model and counting logic to a Flutter phone app.
