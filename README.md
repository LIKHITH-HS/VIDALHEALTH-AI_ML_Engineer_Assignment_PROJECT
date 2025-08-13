# Claim Predictor (PyTorch + FastAPI)

Binary classification of insurance claim likelihood using a simple ANN in PyTorch, with a FastAPI service exposing `/predict`.

## Project Structure
```
.
├─ data/
│  └─ customer_claim_data.csv   # place your CSV here
├─ model.py                     # SimpleANN architecture
├─ preprocess.py                # split + scale + save scaler.pkl
├─ train.py                     # training loop, metrics, save model.pth
├─ app.py                       # FastAPI app with /predict
├─ requirements.txt
├─ Dockerfile
└─ README.md
```

## Dataset
Expected columns in `data/customer_claim_data.csv`:
- age (int)
- annual_income (float)
- health_score (int)
- number_of_dependents (int)
- is_smoker (int 0/1)
- is_claim (int 0/1) target

No missing values expected. If the file is missing, `preprocess.py` will raise a helpful error.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
. .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

## Train
```powershell
python train.py
```
Artifacts created:
- `model.pth`
- `scaler.pkl`

## Run API
```powershell
.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8000
# If port 8000 is in use, try:
# .venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8001
```

## Example Request
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
 -H "Content-Type: application/json" \
 -d '{"age":35,"annual_income":50000,"health_score":7,"number_of_dependents":2,"is_smoker":0}'
```

## API Overview and Testing

Endpoint
- POST `http://127.0.0.1:<port>/predict`

Request schema (JSON)
```json
{
  "age": 35,
  "annual_income": 50000,
  "health_score": 7,
  "number_of_dependents": 2,
  "is_smoker": 0
}
```

Response schema (JSON)
```json
{
  "probability_is_claim": 0.62,
  "predicted_label": 1
}
```

Test with curl (bash)
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"age":25,"annual_income":90000,"health_score":9,"number_of_dependents":0,"is_smoker":0}'
```

Test with PowerShell
```powershell
$body = @{ age=25; annual_income=90000; health_score=9; number_of_dependents=0; is_smoker=0 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict" -ContentType "application/json" -Body $body
```

Test with Postman
- Method: POST
- URL: `http://127.0.0.1:8000/predict`
- Headers: `Content-Type: application/json`
- Body (raw, JSON):
```json
{
  "age": 25,
  "annual_income": 90000,
  "health_score": 9,
  "number_of_dependents": 0,
  "is_smoker": 0
}
```

## Docker
Build and run:
```bash
docker build -t claim-predictor .
docker run -p 8000:8000 claim-predictor
```

## Notes
- Uses `BCEWithLogitsLoss` and saves the best AUC model.
- CPU-only PyTorch (if needed):
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  ```

---

## Assignment Requirements Mapping

1) Build the ANN Model
- Implemented in `model.py` as `SimpleANN` (PyTorch):
  - Input layer: 5 features (`age, annual_income, health_score, number_of_dependents, is_smoker`).
  - Hidden layers: 32 -> 16 units with ReLU activations and Dropout(0.2).
  - Output layer: 1 unit (logit). We use `BCEWithLogitsLoss`, so sigmoid is applied at inference.
- Training and evaluation are in `train.py` using the dataset in `data/` and scaler from `preprocess.py`.
- Metrics printed per epoch on the test split: accuracy, precision, recall, F1, ROC AUC.

2) Deploy the Model Using FastAPI
- Implemented in `app.py`.
- Endpoint: `POST /predict` accepts JSON:
  ```json
  {
    "age": 35,
    "annual_income": 50000,
    "health_score": 7,
    "number_of_dependents": 2,
    "is_smoker": 0
  }
  ```
- Returns: probability of claim and predicted label (threshold 0.5):
  ```json
  { "probability_is_claim": <float>, "predicted_label": 0 or 1 }
  ```

3) Testing and Validation
- Model validation: `train.py` prints metrics on a held-out test split each epoch.
- API testing: run the server and call `/predict` using curl or Swagger UI at `http://127.0.0.1:8000/docs` (or `:8001/docs`).

### Suggested Test Inputs (API)
```json
[
  {"age": 22, "annual_income": 95000, "health_score": 9, "number_of_dependents": 0, "is_smoker": 0},
  {"age": 60, "annual_income": 30000, "health_score": 2, "number_of_dependents": 3, "is_smoker": 1},
  {"age": 45, "annual_income": 50000, "health_score": 5, "number_of_dependents": 1, "is_smoker": 1},
  {"age": 30, "annual_income": 100000, "health_score": 8, "number_of_dependents": 0, "is_smoker": 1},
  {"age": 40, "annual_income": 28000, "health_score": 2, "number_of_dependents": 4, "is_smoker": 0}
]
```

## Troubleshooting
- If the browser cannot reach `0.0.0.0`: use `http://127.0.0.1:<port>` or `http://localhost:<port>` to access the API. `0.0.0.0` is a bind address, not a browsing address.
- If port 8000 is busy, use 8001: `--port 8001` and open `http://127.0.0.1:8001`.
- If `pandas.errors.EmptyDataError` occurs, verify the CSV formatting in `data/customer_claim_data.csv` (header row intact, comma-separated columns).

---

## Submission Instructions (Checklist)

Include the following in your submission package (zip or repo):

1) Dataset
- `data/customer_claim_data.csv`

2) Python Scripts
- `preprocess.py` (read CSV, split, scale, save scaler)
- `model.py` (PyTorch `SimpleANN`)
- `train.py` (training loop + metrics, saves `model.pth`)
- `app.py` (FastAPI `/predict` endpoint)

3) Environment and Run Files
- `requirements.txt`
- `Dockerfile`
- `README.md` (this file, with run/test instructions)

4) Trained Artifacts (optional but recommended)
- `model.pth` and `scaler.pkl` after training, so reviewers can run the API without retraining.

5) How to Test the API (provide at least one of these):
- Local Swagger UI: start the server, then share `http://127.0.0.1:8000/docs` (or `:8001/docs`).
- Example curl request (already included above). For convenience:
  ```bash
  curl -X POST "http://127.0.0.1:8000/predict" \
    -H "Content-Type: application/json" \
    -d '{"age":35,"annual_income":50000,"health_score":7,"number_of_dependents":2,"is_smoker":0}'
  ```
- Docker: reviewers can run
  ```bash
  docker build -t claim-predictor .
  docker run -p 8000:8000 claim-predictor
  ```
  then open `http://127.0.0.1:8000/docs`.
- Optional hosted link: deploy the FastAPI app (e.g., Windsurf App Deploys, Render, Railway) and share the public URL to `/docs` and `/predict`.

Submission Tip: If you cannot include artifacts, clearly state how to reproduce them:
```powershell
python train.py
.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Tooling note: This implementation uses PyTorch (as permitted by the assignment steps allowing Keras or PyTorch). If your rubric strictly requires TensorFlow/Keras, the same architecture and logic can be ported to Keras with identical inputs/outputs. I can provide a Keras version upon request.
