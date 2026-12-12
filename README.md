# Customer Churn Prediction (Machine Learning)

End-to-end binary classification workflow to estimate telecom customer churn. Includes preprocessing, stratified evaluation, a saved model pipeline, CLI inference and Streamlit UI.

## Dataset
Download the IBM Telco Customer Churn CSV from a legitimate source. Save it as `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`. Review source/license; dataset is not committed.

## Setup
```bash
python -m venv .venv
pip install -r requirements.txt
python -m src.train --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv
python -m src.predict --input data/sample_customer.json
streamlit run app.py
```
The training script prints held-out precision, recall, F1, ROC-AUC and confusion matrix. Metrics are generated at runtime; no performance is claimed in advance.

## Pipeline
- Cleans TotalCharges and excludes customerID.
- Imputes numeric/categorical missing values and one-hot encodes categories.
- Trains a class-balanced Random Forest and saves preprocessing with the estimator.
- CLI and Streamlit inference use the same saved pipeline.

Predictions are decision-support signals, not explanations of customer intent. Validate calibration, subgroup performance and data drift before operational use.
