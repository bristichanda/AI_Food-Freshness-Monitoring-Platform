# Food Freshness Monitoring Platform

A simple end-to-end application for food freshness monitoring. The backend runs two trained CNN models and an XGBoost shelf-life model. OpenCV is used for a supporting surface-damage measurement.

## Run

Backend:

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Frontend:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

Create an account, upload an image, enter temperature/humidity/storage information and run the analysis.

## Models

- `backend/models/fruit_detector.pt` — fruit recognition CNN
- `backend/models/freshness_model.pt` — freshness CNN
- `backend/models/shelf_life_model.json` — XGBoost shelf-life regressor

The original uploaded project did not contain the saved Kaggle model binaries, so these models were trained locally for this submission package. The training script is included under `training/`.
