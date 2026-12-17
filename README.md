# MLOps Mini Project: Iris Flower Prediction

This project covers:
- **Experiment 14 – Model Packaging:** train a model, save it with `joblib`, load it, and make a prediction.
- **Experiment 15 – Model Deployment:** expose predictions through FastAPI and a simple browser page.
- **Experiment 16 – Model Monitoring:** compare accuracy on original test data and simulated new data, then recommend retraining when performance falls.

## 1. Setup

Use Python 3.10 or later. Open a terminal in this project folder.

```bash
python -m venv venv
```

Activate the environment:

**Windows**
```bash
venv\Scripts\activate
```

**macOS / Linux**
```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 2. Run Experiment 14 – Model Packaging

```bash
python train_model.py
```

The script trains a Random Forest classifier on the built-in Iris dataset, evaluates it, and saves:
- `model/iris_model.joblib` – trained model and class information.
- `model/test_data.joblib` – test data used for monitoring.

The script then prints the test accuracy and classification report. The model is loaded from the saved file by the deployment and monitoring scripts.

## 3. Run Experiment 15 – Model Deployment

First make sure Experiment 14 has been run. Start the API:

```bash
uvicorn app:app --reload
```

Open these URLs in a browser:
- Web page: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

Enter the four flower measurements on the web page and click **Predict**.

Example API request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

Example response (the confidence value may vary slightly by library version):

```json
{
  "prediction": "setosa",
  "class_id": 0,
  "confidence": 1.0
}
```

Stop the server with `Ctrl+C`.

## 4. Run Experiment 16 – Model Monitoring

```bash
python monitor_model.py
```

The script:
1. Loads the saved model.
2. Calculates accuracy on the original test data.
3. Creates simulated new data with a measurement shift.
4. Calculates accuracy on the new data.
5. Recommends retraining if new accuracy is below 90% or has dropped by more than 5 percentage points.
6. If retraining is recommended, trains a replacement model and saves it as `model/iris_model_retrained.joblib`.

The exact accuracy values are printed when the script is run. They can vary slightly with dependency versions.

## Project structure

```text
mlops_college_project/
├── train_model.py
├── app.py
├── monitor_model.py
├── requirements.txt
├── README.md
└── model/                  # created after training
    ├── iris_model.joblib
    └── test_data.joblib
```

## Conclusion

The experiments demonstrate the basic MLOps lifecycle: model training and packaging, API-based deployment, and performance monitoring. The monitoring step helps identify when incoming data causes a decline in model accuracy and when retraining should be considered.

**Note:** The new data is simulated for an academic demonstration. In a real application, monitoring should use representative, labelled production data and a controlled model-validation process before replacing a deployed model.
