from fastapi import FastAPI
from fastapi import File, UploadFile
from src.predict import predict
app = FastAPI(title = "Pneumonia API")
@app.get("/")
def read_root():
    return {
        "title": "Pneumonia API",
        "description": "Pneumonia API",
        "version": "1.0",
        "routes": {

        }
    }

@app.get("/health")
def read_root():
    return {
        "status": "ok",
    }

@app.get("/train")
def read_root():
    return {

    }
@app.post("/predict")
async def predict(file:UploadFile = File(...)):

    content = await file.read()
    result,confidence = predict(content)

    return {
        "prediction": result,
        "confidence": confidence
    }




