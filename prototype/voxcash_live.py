"""
VoxCash live demo
Webcam -> MobileNetV3Small (TFLite model from the pilot) -> label on screen, voice, running total.

Keys while the window is open:
    SPACE  say the total
    U      undo the last note
    R      reset the total
    Q/ESC  quit

Run:
    python prototype/voxcash_live.py                  use the laptop webcam
    python prototype/voxcash_live.py --camera 1       use another camera
    python prototype/voxcash_live.py --image foto.jpg classify one photo and print the result (no camera)
"""
import argparse
import os
import queue
import subprocess
import threading
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow start-up noise

import cv2
import numpy as np

# ---------------------------------------------------------------- settings
CLASSES = ["10", "100", "no_bill"]   # same order as in training (folder names, sorted)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
MODEL_PATH = os.path.join(ROOT, "models", "voxcash_pilot.tflite")
IMG = 224                # MobileNet input size
CHECK_EVERY = 3          # run the model on every 3rd camera frame
CONFIRM = 5              # same note on 5 checks in a row -> announce it
RESET = 3                # 3 "no bill" checks in a row -> ready for the next note
MIN_CONF = {"10": 0.60, "100": 0.80}   # how sure the model must be before a note counts.
                                       # 100 is stricter for now: the pilot model mixes up the pale 100
                                       # with plain white walls (it never saw walls as "no bill")

LABEL_TEXT = {"10": "10 den", "100": "100 den", "no_bill": "no bill"}
VIOLET, WHITE, DARK, GREEN, GREY = (240, 80, 106), (255, 255, 255), (46, 26, 31), (90, 200, 90), (150, 150, 150)


# ---------------------------------------------------------------- model
def load_interpreter(path):
    """Load the .tflite model with LiteRT if installed, otherwise with TensorFlow."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    interp = Interpreter(model_path=path)
    interp.allocate_tensors()
    return interp


class Classifier:
    def __init__(self, path):
        if not os.path.exists(path):
            raise SystemExit(f"Model not found: {path}\nDownload TFLite_quantized.tflite from Drive "
                             f"(VoxCash_pilot/results), rename it to voxcash_pilot.tflite and put it in the models folder.")
        self.interp = load_interpreter(path)
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        n_out = self.out["shape"][-1]
        if n_out != len(CLASSES):
            raise SystemExit(f"The model has {n_out} outputs but CLASSES has {len(CLASSES)} names.")

    def predict(self, rgb224):
        """rgb224: 224x224x3 uint8 RGB image. Returns one probability per class."""
        x = rgb224.astype(np.float32)[None]          # model does its own scaling (include_preprocessing)
        self.interp.set_tensor(self.inp["index"], x)
        self.interp.invoke()
        return self.interp.get_tensor(self.out["index"])[0]


def guide_box(frame):
    """Portrait 3:4 box in the middle of the frame, like the phone photos the model learned from."""
    h, w = frame.shape[:2]
    bh = int(h * 0.80)                # leaves room for the top and bottom bars
    bw = int(bh * 0.75)
    x0, y0 = (w - bw) // 2, int(h * 0.10)
    return x0, y0, x0 + bw, y0 + bh


def prepare(frame_bgr, box=None):
    """Crop the guide box, BGR -> RGB, resize to 224x224 (same stretch as in training)."""
    if box is not None:
        x0, y0, x1, y1 = box
        frame_bgr = frame_bgr[y0:y1, x0:x1]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (IMG, IMG), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- counting (same logic as the Week 2 baseline)
class Counter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.state, self.candidate, self.streak, self.nobill_streak = "SEARCHING", None, 0, 0
        self.locked, self.total, self.history = None, 0, []

    def update(self, label, conf):
        """Feed one prediction. Returns text to speak, or None."""
        if label == "no_bill":
            self.nobill_streak += 1
            self.candidate, self.streak = None, 0
            if self.state == "LOCKED" and self.nobill_streak >= RESET:
                self.state, self.locked = "SEARCHING", None
            return None
        self.nobill_streak = 0
        if conf < MIN_CONF[label]:               # not sure: wait for clearer frames
            self.candidate, self.streak = None, 0
            return None
        value = int(label)
        if self.state == "LOCKED" and value == self.locked:
            return None                           # same note still in view: do not count again
        if value == self.candidate:
            self.streak += 1
        else:
            self.candidate, self.streak = value, 1
        if self.streak >= CONFIRM:
            self.state, self.locked = "LOCKED", value
            self.total += value
            self.history.append(value)
            self.candidate, self.streak = None, 0
            return f"{value} denars. Total {self.total}."
        return None

    def undo(self):
        if not self.history:
            return "Nothing to undo."
        v = self.history.pop()
        self.total -= v
        return f"Removed {v}. Total {self.total}."


# ---------------------------------------------------------------- voice (runs in the background so the video never freezes)
class Speaker:
    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text):
        print("SAY:", text)
        self.q.put(text)

    def _run(self):
        engine = None
        if os.name != "nt":
            try:
                import pyttsx3
                engine = pyttsx3.init()
            except Exception:
                engine = None
        while True:
            text = self.q.get()
            safe = "".join(ch for ch in text if ch.isalnum() or ch in " .,")
            try:
                if os.name == "nt":   # Windows built-in voice, no extra install needed
                    subprocess.run(["powershell", "-NoProfile", "-Command",
                                    "Add-Type -AssemblyName System.Speech; "
                                    f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')"],
                                   capture_output=True, timeout=15)
                elif engine is not None:
                    engine.say(safe)
                    engine.runAndWait()
            except Exception as e:
                print("(voice not available:", e, ")")


# ---------------------------------------------------------------- drawing
def draw(frame, box, probs, counter, ms):
    x0, y0, x1, y1 = box
    i = int(np.argmax(probs)) if probs is not None else None
    label = CLASSES[i] if i is not None else None
    conf = float(probs[i]) if i is not None else 0.0
    sure = label is not None and label != "no_bill" and conf >= MIN_CONF[label]
    cv2.rectangle(frame, (x0, y0), (x1, y1), GREEN if sure else WHITE, 3)

    # top bar: current prediction
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), DARK, -1)
    if label is not None:
        cv2.putText(frame, f"{LABEL_TEXT[label]}  {conf:.0%}", (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, WHITE, 2)
    cv2.putText(frame, f"Total: {counter.total} den", (frame.shape[1] - 330, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, WHITE, 2)

    # probability bars (on a dark panel so the labels are readable on any background)
    if probs is not None:
        cv2.rectangle(frame, (5, 72), (325, 72 + 32 * len(CLASSES) + 10), DARK, -1)
        for k, (c, p) in enumerate(zip(CLASSES, probs)):
            y = 85 + k * 32
            cv2.putText(frame, LABEL_TEXT[c], (15, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
            cv2.rectangle(frame, (110, y), (110 + 200, y + 22), GREY, 1)
            cv2.rectangle(frame, (110, y), (110 + int(200 * float(p)), y + 22), VIOLET, -1)

    # bottom help line
    h = frame.shape[0]
    cv2.rectangle(frame, (0, h - 36), (frame.shape[1], h), DARK, -1)
    cv2.putText(frame, f"Hold the note in the box   SPACE total  U undo  R reset  Q quit   [{counter.state}, {ms:.0f} ms]",
                (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)


# ---------------------------------------------------------------- main
def classify_image(path, clf):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Could not read {path}")
    probs = clf.predict(prepare(img))
    for c, p in sorted(zip(CLASSES, probs), key=lambda t: -t[1]):
        print(f"{LABEL_TEXT[c]:8s} {p:6.1%}")


def run_camera(cam_index, clf):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(cam_index, backend)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {cam_index}. Close other apps using the camera, or try --camera 1")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    speaker, counter = Speaker(), Counter()
    probs, ms, n = None, 0.0, 0
    print("Camera open. Press Q in the video window to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera stopped sending frames.")
            break
        frame = cv2.flip(frame, 1)   # mirror view, feels natural when you hold something up
        box = guide_box(frame)
        if n % CHECK_EVERY == 0:
            # the model must see the note the right way round, so un-mirror the crop
            crop = prepare(cv2.flip(frame, 1), guide_box(frame))
            t0 = time.perf_counter()
            probs = clf.predict(crop)
            ms = (time.perf_counter() - t0) * 1000
            i = int(np.argmax(probs))
            msg = counter.update(CLASSES[i], float(probs[i]))
            if msg:
                speaker.say(msg)
        draw(frame, box, probs, counter, ms)
        cv2.imshow("VoxCash", frame)
        n += 1

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            speaker.say(f"Total {counter.total} denars.")
        elif key == ord("u"):
            speaker.say(counter.undo())
        elif key == ord("r"):
            counter.reset()
            speaker.say("Total reset.")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="VoxCash live demo")
    ap.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    ap.add_argument("--image", help="classify one image file instead of using the camera")
    ap.add_argument("--model", default=MODEL_PATH, help="path to the .tflite model")
    args = ap.parse_args()
    clf = Classifier(args.model)
    if args.image:
        classify_image(args.image, clf)
    else:
        run_camera(args.camera, clf)
