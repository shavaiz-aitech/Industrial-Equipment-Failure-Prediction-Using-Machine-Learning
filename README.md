# Industrial Equipment Failure Prediction
### Predictive Maintenance Using Machine Learning

A machine learning classification project for predicting
potential industrial equipment failures using operational
parameters from the AI4I 2020 Predictive Maintenance Dataset.

---

## 1. Project Overview

Unexpected equipment failures can interrupt industrial
operations, increase maintenance costs, and affect
production reliability.

This project develops and evaluates machine learning
models to identify potential equipment failures based
on machine operating conditions.

The project focuses on data analysis, classification,
class imbalance handling, model evaluation, threshold
selection, and reusable model deployment code.

**Dataset:** AI4I 2020 Predictive Maintenance Dataset  
**Problem Type:** Binary Classification  
**Selected Model:** XGBoost Classifier  
**Python Version:** 3.11.5

> Dataset limitation: AI4I 2020 is a simulated dataset.
> Results from this project should not be interpreted as
> evidence of real-world industrial deployment performance.

## 2. Project Objectives

- Perform exploratory data analysis on equipment data.
- Identify patterns associated with machine failures.
- Prepare operational features for machine learning.
- Compare multiple classification algorithms.
- Address severe target class imbalance.
- Evaluate models using appropriate classification metrics.
- Select a classification threshold using out-of-fold predictions.
- Save the selected model and build a reusable prediction function.

## 3. Dataset Description

The dataset contains:

- 10,000 observations
- 14 original columns
- 6 primary input features
- 1 binary target variable

### Target Variable

`Machine failure`

| Class | Meaning    | Records | Distribution |
|  ---  |   ---      |   ---   |      ---     |
|   0   | No Failure |   9,66  |      96.61%  |
|   1   | Failure    |   339   |      3.39%   |

The dataset is highly imbalanced. Therefore, accuracy
alone is not sufficient to evaluate model performance.

### Input Features

| Feature | Description |
|---|---|
| Type | Machine product quality type (L, M, H) |
| Air temperature [K] | Air temperature |
| Process temperature [K] | Process temperature |
| Rotational speed [rpm] | Machine rotational speed |
| Torque [Nm] | Applied torque |
| Tool wear [min] | Tool wear time |

The identifiers `UDI` and `Product ID` were excluded
from the predictive feature set.

Failure mode indicators (`TWF`, `HDF`, `PWF`, `OSF`,
`RNF`) were also excluded from the primary model
to avoid target leakage.

## 4. Exploratory Data Analysis

The exploratory analysis included:

- Target class distribution
- Failure rate by machine type
- Numerical feature distributions by failure status
- Feature correlation analysis
- Comparison of operating conditions

### EDA Visualizations

**Failure Class Distribution**

![Failure Class Distribution](reports/figures/01_failure_class_distribution.png)

**Failure Rate by Machine Type**

![Failure Rate by Type](reports/figures/02_failure_rate_by_type.png)

**Numerical Features by Failure Status**

![Numerical Features](reports/figures/03_numerical_features_by_failure.png)

**Feature Correlation Heatmap**

![Correlation Heatmap](reports/figures/04_correlation_heatmap.png)

## 5. Methodology

### Data Preparation

- Selected six primary predictive features.
- Used an 80/20 stratified train-test split.
- Training set: 8,000 observations.
- Testing set: 2,000 observations.
- Applied One-Hot Encoding to the categorical feature.
- Applied Standard Scaling to numerical features.
- Fitted preprocessing on training data only.

### Class Imbalance

The failure class represents only 3.39% of the dataset.

Class-weighting strategies and XGBoost's
`scale_pos_weight` parameter were used to account
for the imbalance.

### Models Evaluated

1. Dummy Classifier
2. Logistic Regression
3. Decision Tree
4. Random Forest
5. XGBoost

Five-fold stratified cross-validation was used for
model comparison on the training data.

## 6. Cross-Validation Results

The following results represent mean performance
across five stratified folds on the training dataset.

| Model | Precision | Recall | F1-score | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy Classifier | 0.0000 | 0.0000 | 0.0000 | 0.0339 | 0.5000 |
| Logistic Regression | 0.1374 | 0.8044 | 0.2346 | 0.4409 | 0.8965 |
| Decision Tree | 0.4994 | 0.7527 | 0.5993 | 0.6269 | 0.8700 |
| Random Forest | 0.8080 | 0.5279 | 0.6374 | 0.7480 | 0.9728 |
| XGBoost | 0.5269 | 0.8119 | 0.6386 | 0.7476 | 0.9715 |

## 7. Threshold Selection

Because the dataset is imbalanced, the default
classification threshold of 0.50 was not assumed
to be optimal.

Out-of-fold probabilities were generated using
five-fold cross-validation on the training data.

The XGBoost threshold of **0.70** produced the
best observed out-of-fold F1-score:

- Precision: 0.6699
- Recall: 0.7565
- F1-score: 0.7106

The threshold was selected using training data,
not by tuning against the independent test set.

## 8. Independent Test Results

The selected XGBoost model was evaluated on the
held-out test dataset containing 2,000 observations.

### XGBoost Performance

| Metric | Test Result |
|---|---:|
| Classification Threshold | 0.70 |
| Accuracy | 0.9825 |
| Precision | 0.7143 |
| Recall | 0.8088 |
| F1-score | 0.7586 |
| PR-AUC | 0.7995 |
| ROC-AUC | 0.9694 |

### Confusion Matrix

| | Predicted No Failure | Predicted Failure |
|---|---:|---:|
| Actual No Failure | 1,910 | 22 |
| Actual Failure | 13 | 55 |

The model correctly identified 55 of the 68 failure
observations in the held-out test set.

It generated 22 false alarms and missed 13 failure
observations.

### Model Evaluation Visualizations

**Confusion Matrix**

![XGBoost Confusion Matrix](reports/figures/05_xgboost_confusion_matrix.png)

**ROC Curve**

![XGBoost ROC Curve](reports/figures/06_xgboost_roc_curve.png)

**Precision-Recall Curve**

![XGBoost Precision Recall Curve](reports/figures/07_xgboost_precision_recall_curve.png)

**Model Performance Comparison**

![Model Performance Comparison](reports/figures/08_model_performance_comparison.png)

## 9. Feature Importance

The XGBoost model's split-based feature importance
ranking identified the following leading features:

| Feature | Importance |
|---|---:|
| Rotational speed [rpm] | 0.241319 |
| Torque [Nm] | 0.229463 |
| Tool wear [min] | 0.208617 |
| Air temperature [K] | 0.109603 |
| Process temperature [K] | 0.071050 |
| Type_L | 0.058563 |
| Type_M | 0.051577 |
| Type_H | 0.029808 |

The three leading features account for approximately
67.94% of the reported feature importance.

These values describe the model's split-based
importance and should not be interpreted as causal
effects or individual prediction explanations.

![XGBoost Feature Importance](reports/figures/09_xgboost_feature_importance.png)

## 10. Model and Prediction Script

The selected model and metadata are saved in:

- `models/xgboost_failure_prediction.joblib`
- `models/model_metadata.json`

A reusable prediction function is provided in:

- `src/predict.py`

The prediction pipeline includes input validation,
preprocessing, probability estimation, and
classification using the selected threshold.

### Installation

Use Python 3.11.5 and install the required packages
from the project root directory:

```bash
pip install -r requirements.txt
```

### Prediction Example

Run the following example from the project root:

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

### Example Output

```text
Predicted Status: No Failure
Predicted Class: 0
Failure Probability: 0.0098
Selected Threshold: 0.70
```

The example output was verified using the saved model.

The returned probability is a model-estimated score
based on the simulated dataset. It is not a calibrated
real-world equipment failure risk.

For further usage details, see
[`docs/model_usage.md`](docs/model_usage.md).

## 11. Project Structure

```text
Industrial-Equipment-Failure-Prediction-Using-Machine-Learning/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── notebooks/
│   └── Industrial_Equipment_Failure.ipynb
│
├── src/
│   └── predict.py
│
├── models/
│   ├── xgboost_failure_prediction.joblib
│   └── model_metadata.json
│
├── reports/
│   └── figures/
│
├── docs/
│   └── model_usage.md
│
├── deliverables/
│   └── linkedin_assets/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 12. Limitations and Future Improvements

### Limitations

- The dataset is simulated rather than collected from
  real industrial equipment.
- Model performance has been evaluated on a held-out
  split of the same dataset.
- The predicted probabilities have not been established
  as calibrated real-world failure probabilities.
- The model has not undergone real-world deployment
  or operational validation.

### Future Improvements

- Validate the model using authorized real industrial data.
- Investigate probability calibration.
- Evaluate performance across different operating conditions.
- Develop monitoring and model-drift detection procedures.
- Integrate validated predictions into a suitable
  maintenance decision-support workflow.

## 13. Reproducibility

The project uses pinned Python package versions
in `requirements.txt`.

The saved model includes its preprocessing pipeline,
and the metadata file records the selected threshold
and evaluation information.

The notebook provides the analysis and modelling workflow.

## 14. Disclaimer

This project is intended for educational, research,
and portfolio demonstration purposes.

It is not a certified predictive maintenance solution.
Predictions must not be used as the sole basis for
industrial safety, maintenance, or operational decisions.

The dataset's simulated nature and the model's
validation limitations should be considered before
any real-world application.

---

**Project:** Industrial Equipment Failure Prediction  
**Approach:** Machine Learning / Predictive Maintenance  
**Primary Model:** XGBoost Classifier
