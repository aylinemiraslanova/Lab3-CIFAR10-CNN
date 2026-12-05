import json
import sys
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "model.keras"
LABELS_PATH = "class_labels.json"

_model = None
_labels = None


def _load():
    global _model, _labels
    if _model is None:
        _model = tf.keras.models.load_model(MODEL_PATH)
        with open(LABELS_PATH) as f:
            _labels = json.load(f)
    return _model, _labels


def predict(image):
    # image: file path, PIL image, or numpy array (32x32x3, uint8 0-255 or float 0-1).
    # Returns one of the 10 CIFAR-10 class names.
    model, labels = _load()
    if isinstance(image, str):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB").resize((32, 32)))
    x = np.asarray(image, dtype="float32")
    if x.max() > 1.0:
        x = x / 255.0
    x = x.reshape(1, 32, 32, 3)
    probs = (model.predict(x, verbose=0) + model.predict(x[:, :, ::-1, :], verbose=0)) / 2.0
    return labels[str(int(np.argmax(probs)))]


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path, "->", predict(path))
