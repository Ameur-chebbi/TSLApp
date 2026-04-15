je veux juste le code de application.py 
en premier vu user voir  choisir le mode d utilisation 
1 :  mode de input (text ou voice)
2 : mode de ouvrir le camera pour le detction de mouvment selon le model ) 
 on considera ca ce lode de mon application.py maintainent : 
import json
from collections import deque, Counter

import cv2
import numpy as np
import tensorflow as tf

# =========================
# CUSTOM DENSE LAYER FOR COMPATIBILITY
# =========================
class CustomDense(tf.keras.layers.Dense):
    def __init__(self, quantization_config=None, **kwargs):
        # Remove quantization_config if present to avoid unrecognized argument error
        kwargs.pop('quantization_config', None)
        super().__init__(**kwargs)

# =========================
# CONFIG
# =========================
MODEL_PATH = "model_tsl.h5"
CLASS_MAPPING_PATH = "outputs/class_mapping.json"
INPUT_SIZE = (128, 128)

CONFIDENCE_THRESHOLD = 0.60
HISTORY_SIZE = 12

CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540
SIDE_PANEL_WIDTH = 320

ROI_SIZE = 280

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model(MODEL_PATH, compile=False, custom_objects={'Dense': CustomDense})

# =========================
# LOAD CLASS MAPPING
# =========================
with open(CLASS_MAPPING_PATH, "r", encoding="utf-8") as f:
    class_mapping = json.load(f)

class_mapping = {int(k): v for k, v in class_mapping.items()}

# =========================
# PREDICTION HISTORY
# =========================
prediction_history = deque(maxlen=HISTORY_SIZE)


def preprocess_frame(frame):
    img = cv2.resize(frame, INPUT_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0

    mean = np.mean(img)
    std = np.std(img)
    adjusted_std = max(std, 1.0 / np.sqrt(img.size))
    img = (img - mean) / adjusted_std

    img = np.expand_dims(img, axis=0)
    return img


def get_stable_prediction(pred_class, confidence):
    prediction_history.append((pred_class, confidence))

    labels_only = [item[0] for item in prediction_history]
    most_common = Counter(labels_only).most_common(1)[0][0]

    confs = [conf for cls, conf in prediction_history if cls == most_common]
    avg_conf = float(np.mean(confs)) if confs else 0.0

    return most_common, avg_conf


def extract_word(full_label):
    if "/" in full_label:
        return full_label.split("/", 1)[1]
    return full_label


# =========================
# START CAMERA
# =========================
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

print("Webcam lancée - Appuie sur Q pour quitter")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))

    # UI canvas
    ui = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH + SIDE_PANEL_WIDTH, 3), dtype=np.uint8)
    ui[:, :CAMERA_WIDTH] = frame
    ui[:, CAMERA_WIDTH:] = (25, 25, 25)

    # ROI
    h, w, _ = frame.shape
    x1 = (w - ROI_SIZE) // 2
    y1 = (h - ROI_SIZE) // 2
    x2 = x1 + ROI_SIZE
    y2 = y1 + ROI_SIZE

    roi = frame[y1:y2, x1:x2]

    # draw detection square
    cv2.rectangle(ui, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(ui, "Place ta main ici", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    detected_word = "..."

    # prediction
    if roi.size != 0:
        input_tensor = preprocess_frame(roi)
        preds = model.predict(input_tensor, verbose=0)[0]

        pred_index = int(np.argmax(preds))
        confidence = float(preds[pred_index])

        stable_index, stable_conf = get_stable_prediction(pred_index, confidence)

        if stable_conf >= CONFIDENCE_THRESHOLD:
            label = class_mapping.get(stable_index, "")
            detected_word = extract_word(label)

    # =========================
    # DISPLAY WORD (BIG TEXT)
    # =========================
    panel_x = CAMERA_WIDTH + 20

    cv2.putText(ui, "Mot detecte", (panel_x, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    cv2.putText(ui, detected_word, (panel_x, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 4)

    # bottom bar
    cv2.rectangle(ui, (0, CAMERA_HEIGHT - 35),
                  (CAMERA_WIDTH + SIDE_PANEL_WIDTH, CAMERA_HEIGHT),
                  (40, 40, 40), -1)

    cv2.putText(ui, "Q pour quitter", (20, CAMERA_HEIGHT - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)

    # show
    cv2.imshow("TSL Recognition", ui)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()