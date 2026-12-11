from scipy.special import logit

from pathlib import Path
import joblib
import json
import pandas as pd
import numpy as np

# Project directory
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Load saved artifacts
model = joblib.load(
    MODEL_DIR / "lightgbm_model.pkl"
)

calibrator = joblib.load(
    MODEL_DIR / "probability_calibrator.pkl"
)

feature_columns = list(joblib.load(
    MODEL_DIR / "feature_columns.pkl"
))

with open(MODEL_DIR / "model_metadata.json") as f:
    metadata = json.load(f)

THRESHOLD = metadata["calibrated_threshold"]


def predict_risk(customer_data):

    data = pd.DataFrame(customer_data).copy()

    # Validate required features
    missing = [
        col for col in feature_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    # Maintain training feature order
    data = data[feature_columns]

    # Generate raw risk scores
    raw_scores = model.predict_proba(data)[:, 1]

    # Apply probability calibration
    probabilities = calibrator.predict_proba(
        logit(np.clip(raw_scores, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    )[:, 1]

    # Classify risk using calibrated threshold
    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    risk_categories = np.where(
        predictions == 1,
        "High Risk",
        "Lower Risk"
    )

    return pd.DataFrame({
        "Raw_Risk_Score": raw_scores,
        "Default_Probability": probabilities,
        "Default_Probability_Percentage":
            probabilities * 100,
        "Predicted_Class": predictions,
        "Risk_Category": risk_categories
    }, index=data.index)
