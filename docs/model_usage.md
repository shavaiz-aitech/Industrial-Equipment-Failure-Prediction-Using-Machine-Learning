# Industrial Equipment Failure Prediction
## Model Usage Guide

### 1. Overview

This project uses a trained XGBoost classification model
to predict potential industrial equipment failures.

The model was developed using the AI4I 2020 Predictive
Maintenance Dataset, which is a simulated dataset.

This model is intended for educational, research, and
demonstration purposes. It has not been validated for
real-world industrial deployment.

### 2. Model Files

The trained model and its metadata are stored in:

- `models/xgboost_failure_prediction.joblib`
- `models/model_metadata.json`

The reusable prediction function is available in:

- `src/predict.py`

The prediction script automatically locates the model
files relative to the project directory.

### 3. Required Input Features

The prediction function requires the following six features:

| Feature | Description |
|---|---|
| Type | Machine product type: L, M, or H |
| Air temperature [K] | Air temperature in Kelvin |
| Process temperature [K] | Process temperature in Kelvin |
| Rotational speed [rpm] | Rotational speed in revolutions per minute |
| Torque [Nm] | Applied torque in Newton-meters |
| Tool wear [min] | Tool wear time in minutes |

All six features must be provided.

### 4. Using the Prediction Function

Make sure the required Python packages are installed
and the project directory structure is maintained.

Example:

```python
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd()

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from predict import predict_machine_failure

sample_input = {
    "Type": "L",
    "Air temperature [K]": 300.5,
    "Process temperature [K]": 310.2,
    "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 45.0,
    "Tool wear [min]": 120
}

result = predict_machine_failure(sample_input)

print(result)
```

Run the example from the project root directory.
If using a different working directory, set
`PROJECT_ROOT` to the actual project root path.

### 5. Example Prediction Output

For the sample input above, the verified prediction was:

- Predicted Status: No Failure
- Predicted Class: 0
- Failure Probability: 0.0098
- Selected Threshold: 0.70

The numerical probability may vary if the model
or its underlying files are changed.

### 6. Understanding the Output

The prediction function returns a dictionary containing:

| Output | Meaning |
|---|---|
| `predicted_status` | Predicted status: Failure or No Failure |
| `predicted_class` | Binary prediction: 0 or 1 |
| `failure_probability` | Model-estimated probability of failure |
| `threshold` | Classification threshold used by the model |

Class interpretation:

- `0`: No Failure predicted
- `1`: Failure predicted

### 7. Classification Threshold

The selected classification threshold is **0.70**.

A predicted failure probability greater than or equal
to this threshold results in class 1 (Failure).

A probability below this threshold results in
class 0 (No Failure).

The threshold was selected using out-of-fold
predictions on the training data.

### 8. Input Validation

The prediction function includes input validation.

It checks:

- Missing required features
- Unexpected extra features
- Invalid machine type
- Invalid numerical values
- Non-finite numerical values

Invalid inputs raise an appropriate error rather
than silently proceeding with a prediction.

### 9. Important Limitations

- The AI4I 2020 dataset is simulated.
- The model has not been validated using real industrial
  operating data.
- Predicted probabilities should not be interpreted as
  calibrated real-world failure risks.
- Model predictions do not establish the actual
  physical condition of industrial equipment.
- This project is not a certified industrial
  predictive maintenance system.

Real-world deployment would require validation using
authorized operational data, domain expertise,
monitoring, and an appropriate safety assessment.
