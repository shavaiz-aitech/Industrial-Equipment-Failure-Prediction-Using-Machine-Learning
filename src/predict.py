import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path


# ------------------------------------------------------------
# PROJECT PATHS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT / "models" / "xgboost_failure_prediction.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT / "models" / "model_metadata.json"
)


# ------------------------------------------------------------
# LOAD MODEL AND METADATA
# ------------------------------------------------------------

def load_model_and_metadata():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    return model, metadata


# ------------------------------------------------------------
# MACHINE FAILURE PREDICTION FUNCTION
# ------------------------------------------------------------

def predict_machine_failure(input_data):

    model, metadata = load_model_and_metadata()

    required_features = metadata["features"]
    threshold = float(metadata["threshold"])

    if not isinstance(input_data, dict):
        raise TypeError("Input must be provided as a dictionary.")

    missing_features = [
        feature for feature in required_features
        if feature not in input_data
    ]

    extra_features = [
        feature for feature in input_data
        if feature not in required_features
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    if extra_features:
        raise ValueError(
            f"Unexpected features: {extra_features}"
        )

    # Validate categorical feature
    valid_types = ["L", "M", "H"]

    if input_data["Type"] not in valid_types:
        raise ValueError(
            f"Type must be one of {valid_types}."
        )

    # Validate numerical features
    numerical_features = [
        feature for feature in required_features
        if feature != "Type"
    ]

    validated_input = {"Type": input_data["Type"]}

    for feature in numerical_features:

        try:
            value = float(input_data[feature])
        except (TypeError, ValueError):
            raise ValueError(
                f"{feature} must be a valid numerical value."
            )

        if not np.isfinite(value):
            raise ValueError(
                f"{feature} must be finite."
            )

        validated_input[feature] = value

    # Create DataFrame in the original training feature order
    input_df = pd.DataFrame(
        [[validated_input[feature] for feature in required_features]],
        columns=required_features
    )

    # Predict failure probability
    failure_probability = float(
        model.predict_proba(input_df)[0, 1]
    )

    # Apply selected classification threshold
    predicted_class = int(
        failure_probability >= threshold
    )

    predicted_status = (
        "Failure" if predicted_class == 1
        else "No Failure"
    )

    return {
        "predicted_status": predicted_status,
        "predicted_class": predicted_class,
        "failure_probability": failure_probability,
        "threshold": threshold
    }
