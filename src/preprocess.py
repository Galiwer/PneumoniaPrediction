import numpy as np

def preprocess(image):

    img = image.open(image)
    img = img.resize((224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    return img
