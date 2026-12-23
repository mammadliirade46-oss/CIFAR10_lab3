
import os, sys, json
import numpy as np
import keras
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
model = keras.models.load_model(os.path.join(HERE, "model.keras"), compile=False)
with open(os.path.join(HERE, "class_labels.json")) as f:
    LABELS = json.load(f)

def predict(image):
    '''image: file path, or a 32x32x3 RGB array with values 0-255. Returns a label.'''
    if isinstance(image, str):
        image = Image.open(image).convert("RGB").resize((32, 32))
    x = np.asarray(image, dtype="float32")
    assert x.shape == (32, 32, 3), "Expected a 32x32 RGB image"
    probs = model.predict(x[None] / 255.0, verbose=0)
    return LABELS[str(int(probs.argmax()))]

if __name__ == "__main__":
    print(predict(sys.argv[1]))
