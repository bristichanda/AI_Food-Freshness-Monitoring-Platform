# Training

`train_models.py` trains three local models and saves them into `backend/models/`:

1. `fruit_detector.pt` — CNN fruit recognition model.
2. `freshness_model.pt` — CNN fresh/rotten classifier.
3. `shelf_life_model.json` — XGBoost regression model using fruit, freshness and storage features.

The training data is generated locally so the submission stays self-contained. It uses controlled variations of fruit shapes and simulated deterioration rather than requiring a separate dataset download.
