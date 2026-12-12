"""Predict churn probability from a customer JSON record."""
import argparse,json,joblib,pandas as pd
def main():
 p=argparse.ArgumentParser(); p.add_argument("--input",required=True); p.add_argument("--model",default="models/churn_pipeline.joblib"); p.add_argument("--threshold",type=float,default=.5); a=p.parse_args()
 bundle=joblib.load(a.model); row=json.load(open(a.input,encoding="utf-8")); X=pd.DataFrame([row]).reindex(columns=bundle["features"])
 probability=float(bundle["pipeline"].predict_proba(X)[0,1])
 print(json.dumps({"churn_probability":round(probability,4),"predicted_churn":probability>=a.threshold,"threshold":a.threshold},indent=2))
if __name__=="__main__": main()
