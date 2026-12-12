"""Streamlit interface for the trained churn model."""
import joblib,pandas as pd,streamlit as st
st.set_page_config(page_title="Customer Churn Predictor",page_icon="📊")
st.title("Customer Churn Prediction")
st.caption("Decision-support demonstration; not a definitive prediction of customer intent.")
try: bundle=joblib.load("models/churn_pipeline.joblib")
except FileNotFoundError: st.warning("Train first: python -m src.train --data data/your_dataset.csv"); st.stop()
st.write("Enter the fields used by your training dataset.")
values={}
for feature in bundle["features"]: values[feature]=st.text_input(feature)
if st.button("Estimate churn"):
 try:
  X=pd.DataFrame([{k:(None if v=="" else v) for k,v in values.items()}]).reindex(columns=bundle["features"])
  score=float(bundle["pipeline"].predict_proba(X)[0,1]); st.metric("Estimated churn probability",f"{score:.1%}")
 except Exception as exc: st.error(f"Unable to score input: {exc}")
