"""
FastAPI application for Iris predictions.
Run after training: uvicorn app:app --reload
Open http://127.0.0.1:8000 for the simple web page.
"""
from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "iris_model.joblib"

if not MODEL_PATH.exists():
    raise RuntimeError("Model not found. Run 'python train_model.py' first.")

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
target_names = artifact["target_names"]

app = FastAPI(title="Iris Flower Prediction API", version="1.0")

class FlowerInput(BaseModel):
    sepal_length: float = Field(gt=0, description="Sepal length in cm")
    sepal_width: float = Field(gt=0, description="Sepal width in cm")
    petal_length: float = Field(gt=0, description="Petal length in cm")
    petal_width: float = Field(gt=0, description="Petal width in cm")

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
      <title>Iris Flower Predictor</title>
      <style>
        body { font-family: Arial; max-width: 560px; margin: 50px auto; padding: 20px; }
        input { width: 100%; padding: 9px; margin: 6px 0 14px; box-sizing: border-box; }
        button { padding: 11px 18px; background: #1769aa; color: white; border: 0; cursor: pointer; }
        #result { margin-top: 18px; font-weight: bold; }
      </style>
    </head>
    <body>
      <h2>Iris Flower Prediction</h2>
      <p>Enter flower measurements in centimetres.</p>
      <form id="predictForm">
        <label>Sepal length</label><input name="sepal_length" type="number" step="0.1" value="5.1" required>
        <label>Sepal width</label><input name="sepal_width" type="number" step="0.1" value="3.5" required>
        <label>Petal length</label><input name="petal_length" type="number" step="0.1" value="1.4" required>
        <label>Petal width</label><input name="petal_width" type="number" step="0.1" value="0.2" required>
        <button type="submit">Predict</button>
      </form>
      <div id="result"></div>
      <script>
        document.getElementById("predictForm").addEventListener("submit", async (e) => {
          e.preventDefault();
          const form = new FormData(e.target);
          const data = Object.fromEntries(form.entries());
          for (const key in data) data[key] = Number(data[key]);
          const response = await fetch("/predict", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(data)
          });
          const result = await response.json();
          document.getElementById("result").innerText =
            response.ok ? "Predicted flower: " + result.prediction :
            "Error: " + (result.detail || "Invalid input");
        });
      </script>
    </body>
    </html>
    """

@app.post("/predict")
def predict(flower: FlowerInput):
    values = [[
        flower.sepal_length, flower.sepal_width,
        flower.petal_length, flower.petal_width
    ]]
    prediction = int(model.predict(np.array(values))[0])
    probabilities = model.predict_proba(np.array(values))[0]
    return {
        "prediction": target_names[prediction],
        "class_id": prediction,
        "confidence": round(float(np.max(probabilities)), 4)
    }

@app.get("/health")
def health():
    return {"status": "healthy", "model": "iris_model.joblib"}
