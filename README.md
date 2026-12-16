# VoxCash

Offline banknote recognition with voice output for visually impaired users.
Hold a Macedonian banknote in front of the camera, and VoxCash says its value out loud and keeps a running total.

ECS-609 Introduction to Artificial Intelligence · Esra Latifi

**Built with:** Python, TensorFlow / TensorFlow Lite (MobileNetV3Small), OpenCV, SQLite, Google Colab

---

## Live prototype

A webcam demo running the trained MobileNetV3Small model (TFLite, quantized, 1.1 MB, about 9 ms per check).
A note is counted after 5 confident checks in a row, only once, and the value and total are spoken.

| | |
|---|---|
| ![10 denars recognized](docs/images/live_10.png) | ![Folded 10 recognized at 91%](docs/images/live_10_folded.png) |
| ![10 denars at an angle](docs/images/live_10_folded_side.png) | ![10 denars in hand](docs/images/live_10_in_hand.png) |

- The 10 denar note is recognized reliably, including folded (91%) and held in the hand.
- The 100 is harder, and a plain white wall is sometimes taken for a 100: the model learned from phone photos on tables and never saw a plain wall as "no bill" (domain shift). For now the 100 needs 80% confidence before it is counted.

## Grid experiment

Each photo is cut into a grid, the model is trained on the squares, and the squares vote on the final answer.
Tested on 30 real test photos (10 den, 100 den, no bill):

| Grid | 1×1 | 2×2 | 3×3 | 4×4 |
|---|---|---|---|---|
| Accuracy | 60% | **90%** | 63% | 50% |

![Grid accuracy](results/grid/grid_accuracy.png)

In these photos the note fills only part of the image, so with 4×4 most squares show background and vote "no bill".
**Next:** the 4×4 grid on a new dataset filmed close up, so the note fills the frame.

## Run

```
py -3.12 -m pip install -r requirements.txt
py -3.12 prototype/voxcash_live.py
```
Keys: SPACE total, U undo, R reset, Q quit.

## Repository

`prototype/` live demo · `models/` trained model · `notebooks/` Colab experiments · `results/` tables and charts · `baseline/` non-AI baseline (Week 2) · `docs/` screenshots and reports

Photos are stored in Google Drive, not in this repository.