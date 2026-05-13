from io import BytesIO

import numpy as np
from PIL import Image


def preprocess(image, target_size=(224, 224)):
    if isinstance(image, (bytes, bytearray)):
        image = Image.open(BytesIO(image))
    elif hasattr(image, "read"):
        image = Image.open(image)

    img = image.convert("RGB").resize(target_size)
    img = np.array(img, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=0)

    return img
