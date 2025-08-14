from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import pickle
import os
from PIL import Image

# ================== FASTAPI SETUP ==================
app = FastAPI()

# Enable CORS so HTML can make requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================== LOAD MODEL ==================
MODEL_PATH = "full_model_3_checkpoint.keras"   #  Use MobileNet model
model = load_model(MODEL_PATH)

# Load labels
with open("labels.pkl", "rb") as f:
    labels = pickle.load(f) if os.path.exists("labels.pkl") else ["NORMAL", "BACTERIA", "VIRUS"]

IMG_SIZE = (224, 224)

# ================== ROUTES ==================
@app.get("/")
async def serve_html():
    """Serves the upload page"""
    with open("pages/upload.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read(), status_code=200)

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """Receives an image, predicts class, and returns JSON"""
    try:
        # Read image
        image = Image.open(file.file).convert("RGB")
        image = image.resize(IMG_SIZE)
        img_array = img_to_array(image) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        preds = model.predict(img_array)
        pred_class = np.argmax(preds, axis=1)[0]
        confidence = float(np.max(preds))

        return JSONResponse({
            "prediction": labels[pred_class] if pred_class < len(labels) else str(pred_class),
            "confidence": confidence
        })

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

# ================== RUN ==================
if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
