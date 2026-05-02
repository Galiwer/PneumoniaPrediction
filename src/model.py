from keras import layers
from keras.src.applications.mobilenet_v2 import MobileNetV2
from tensorflow.keras import models

def model():
    model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet',
    )

    model.trainable = False

    model = models.Sequential([
        model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid'),
    ])

    return model
