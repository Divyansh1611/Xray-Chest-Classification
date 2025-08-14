# Chest X-ray Pneumonia Detection API

This project uses a trained MobileNet model to classify chest X-ray images into:

- **NORMAL**
- **BACTERIA**
- **VIRUS**

The project provides:

- A **FastAPI backend** to handle predictions
- An **HTML upload page** to interact with the API
- JSON responses with prediction and confidence score

---

## 📂 Project Structure

PROJECT/
│── app.py # FastAPI backend
│── full_model_3_checkpoint.keras # Saved model
│── labels.pkl # Labels (optional)
│── requirements.txt # Dependencies
│── README.md # Instructions
│── pages/
│ └── upload.html # Upload page for images

## Install required dependencies

pip install -r requirements.txt

## How to Run the API

-Start the FastAPI server:
uvicorn app:app --reload

or

python -m uvicorn app:app --reload

-Open your browser and go to:
http://127.0.0.1:8000

# Upload a chest X-ray image → Receive prediction as JSON.
