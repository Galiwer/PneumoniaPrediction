from src.preprocess import preprocess
import tensorflow as tf

modelpath = 'model/model.h5'

model = tf.keras.models.load_model(modelpath)
def predict(image):

    imagearray = preprocess(image)
    prediction  = model.predict(imagearray)[0][0]

    if prediction > 0.5:
        result = "Pneumonia"
        confidence = float(prediction)
    else:
        result = "Normal"
        confidence = float(1 - prediction)

    return {
        "result": result,
        "confidence" : confidence
    }