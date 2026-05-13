from src.preprocess import preprocess
import tensorflow as tf
import os

modelpath_keras = 'model/model.keras'
modelpath_h5 = 'model/model.h5'
PNEUMONIA_THRESHOLD = 0.93

# Load model, preferring .keras format but falling back to .h5 if .keras doesn't exist
if os.path.exists(modelpath_keras):
    model = tf.keras.models.load_model(modelpath_keras)
elif os.path.exists(modelpath_h5):
    model = tf.keras.models.load_model(modelpath_h5)
else:
    raise FileNotFoundError(f"Model file not found. Checked: {modelpath_keras}, {modelpath_h5}")
def predict(image):

    input_shape = model.input_shape[1:3]
    imagearray = preprocess(image, target_size=input_shape)
    prediction = float(model.predict(imagearray, verbose=0)[0][0])

    if prediction >= PNEUMONIA_THRESHOLD:
        result = "Pneumonia"
        confidence = prediction
    else:
        result = "Normal"
        confidence = 1 - prediction

    return {
        "result": result,
        "confidence": confidence,
        "raw_score": prediction,
        "threshold": PNEUMONIA_THRESHOLD,
    }