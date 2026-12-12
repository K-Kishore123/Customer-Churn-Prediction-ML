"""Train and evaluate a reusable customer churn classification pipeline."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

def main():
 p=argparse.ArgumentParser(); p.add_argument("--data",default="data/WA_Fn-UseC_-Telco-Customer-Churn.csv"); p.add_argument("--target",default="Churn"); p.add_argument("--output",default="models/churn_pipeline.joblib"); a=p.parse_args()
 df=pd.read_csv(a.data)
 if a.target not in df: raise SystemExit(f"Target '{a.target}' not found.")
 y=df[a.target].astype(str).str.strip().str.lower().map({"yes":1,"no":0,"1":1,"0":0})
 if y.isna().any(): raise SystemExit("Target must contain Yes/No or 1/0.")
 X=df.drop(columns=[a.target]).drop(columns=["customerID"],errors="ignore").copy()
 if "TotalCharges" in X: X["TotalCharges"]=pd.to_numeric(X["TotalCharges"],errors="coerce")
 nums=X.select_dtypes(include="number").columns.tolist(); cats=[c for c in X if c not in nums]
 prep=ColumnTransformer([("num",SimpleImputer(strategy="median"),nums),("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),cats)])
 pipe=Pipeline([("prep",prep),("model",RandomForestClassifier(n_estimators=300,min_samples_leaf=2,class_weight="balanced",random_state=42,n_jobs=-1))])
 Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
 pipe.fit(Xtr,ytr); pred=pipe.predict(Xte); prob=pipe.predict_proba(Xte)[:,1]
 print(classification_report(yte,pred,zero_division=0)); print("Confusion matrix:\n",confusion_matrix(yte,pred)); print("ROC-AUC:",round(roc_auc_score(yte,prob),4))
 out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); joblib.dump({"pipeline":pipe,"features":X.columns.tolist()},out); print("Saved:",out)
if __name__=="__main__": main()
