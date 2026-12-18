import os, uuid, pickle, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_file
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-secret-for-production")
STORE = Path(tempfile.gettempdir()) / "bank_fraud_sessions"
STORE.mkdir(exist_ok=True)
MAX_UPLOAD = 50 * 1024 * 1024
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD

def sid():
    if "sid" not in session: session["sid"] = uuid.uuid4().hex
    p = STORE / session["sid"]; p.mkdir(exist_ok=True)
    return p

def save(name, obj):
    with open(sid() / name, "wb") as f: pickle.dump(obj, f)

def load(name):
    p = sid() / name
    if not p.exists(): return None
    with open(p, "rb") as f: return pickle.load(f)

def home(message=None, preview=None, split_info=None, results=None, predictions=None):
    return render_template("index.html", message=message, preview=preview,
        split_info=split_info or load("split.json"), results=results,
        predictions=predictions, dataset_info=load("dataset.json"))

@app.get("/")
def index(): return home()

@app.post("/upload")
def upload():
    f = request.files.get("file")
    if not f or not f.filename.lower().endswith(".csv"):
        return home("Please choose a CSV file.")
    try:
        df = pd.read_csv(f)
        if df.empty or len(df.columns) < 2: raise ValueError("CSV must contain rows, features and a target column.")
        df = df.replace([np.inf, -np.inf], np.nan)
        df.to_pickle(sid() / "dataset.pkl")
        info = {"rows": int(len(df)), "columns": int(len(df.columns)), "target": str(df.columns[-1])}
        save("dataset.json", info)
        return home(f"Dataset uploaded: {len(df):,} rows and {len(df.columns)} columns.", df.head(8).to_html(classes="data-table", index=False))
    except Exception as e: return home(f"Could not read CSV: {e}")

@app.post("/split")
def split():
    df = load("dataset.pkl")
    if df is None: return home("Upload a training CSV before splitting.")
    try:
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        X, y = df.iloc[:, :-1].copy(), df.iloc[:, -1].copy()
        if y.nunique() < 2: raise ValueError("The target column must contain at least two classes.")
        # Convert categorical feature columns consistently.
        for c in X.select_dtypes(include=["object", "category"]).columns:
            X[c] = X[c].astype("category").cat.codes
        enc = LabelEncoder(); y = enc.fit_transform(y.astype(str))
        stratify = y if np.min(np.bincount(y)) >= 2 else None
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=stratify)
        save("train.pkl", (Xtr, Xte, ytr, yte, list(X.columns), enc.classes_.tolist()))
        import json
        info = {"train_rows":len(Xtr),"test_rows":len(Xte),"features":len(X.columns),"target":str(df.columns[-1])}
        (sid()/"split.json").write_text(json.dumps(info))
        return home("Dataset split successfully.", split_info=info)
    except Exception as e: return home(f"Could not split dataset: {e}")

MODELS = {
 "catboost": lambda n: CatBoostClassifier(iterations=180, depth=6, learning_rate=.08, verbose=False, thread_count=2, allow_writing_files=False),
 "xgboost": lambda n: XGBClassifier(n_estimators=180, max_depth=5, learning_rate=.08, subsample=.85, colsample_bytree=.85, eval_metric="logloss", n_jobs=2, tree_method="hist"),
 "lightgbm": lambda n: LGBMClassifier(n_estimators=180, max_depth=-1, learning_rate=.08, num_leaves=31, n_jobs=2, verbosity=-1)
}

@app.post("/train/<model_name>")
@app.post("/run_<model_name>")
def train(model_name):
    if model_name not in MODELS: return home("Unknown model.")
    data = load("train.pkl")
    if data is None: return home("Upload and split your dataset before training a model.")
    Xtr, Xte, ytr, yte, columns, classes = data
    try:
        model = MODELS[model_name](len(columns))
        model.fit(Xtr, ytr)
        pred = model.predict(Xte).astype(int).ravel()
        proba = model.predict_proba(Xte)
        auc = None
        if len(np.unique(yte)) == 2:
            auc = round(float(roc_auc_score(yte, proba[:,1]))*100, 2)
        metrics = {"model":model_name.upper(),"accuracy":round(accuracy_score(yte,pred)*100,2),
          "precision":round(precision_score(yte,pred,average="weighted",zero_division=0)*100,2),
          "recall":round(recall_score(yte,pred,average="weighted",zero_division=0)*100,2),
          "f1":round(f1_score(yte,pred,average="weighted",zero_division=0)*100,2),
          "roc_auc":auc,"confusion":confusion_matrix(yte,pred).tolist()}
        save(model_name+".pkl", model); save("model_meta.pkl", {"columns":columns,"classes":classes})
        save(model_name+"_metrics.pkl", metrics)
        return home(f"{model_name.upper()} training completed.", results=metrics)
    except Exception as e:
        app.logger.exception("Model training failed")
        return home(f"{model_name.upper()} training failed: {e}")

@app.post("/predict")
@app.post("/predict_lightgbm_model")
def predict():
    model = load("lightgbm.pkl"); meta = load("model_meta.pkl")
    if model is None or meta is None: return home("Train LightGBM successfully before prediction.")
    f = request.files.get("new_data_file") or request.files.get("file")
    if not f or not f.filename.lower().endswith(".csv"): return home("Choose a valid prediction CSV.")
    try:
        data = pd.read_csv(f)
        missing = [c for c in meta["columns"] if c not in data.columns]
        extra = [c for c in data.columns if c not in meta["columns"]]
        if missing: return home("Prediction CSV is missing required columns: " + ", ".join(missing[:10]))
        data = data[meta["columns"]].copy()
        for c in data.select_dtypes(include=["object","category"]).columns:
            data[c] = data[c].astype("category").cat.codes
        data = data.replace([np.inf,-np.inf],np.nan).fillna(0)
        pred = model.predict(data).astype(int).ravel()
        prob = model.predict_proba(data)
        labels = meta["classes"]
        out = pd.DataFrame({"Prediction":["Fraud" if int(v)==1 else "Not Fraud" for v in pred],
            "Fraud probability":np.round(prob[:,1]*100,2) if prob.shape[1]>1 else np.zeros(len(pred))})
        out.to_csv(sid()/"predictions.csv",index=False)
        return home(f"Predicted {len(out):,} transactions. Extra input columns ignored: {len(extra)}.", predictions=out.to_html(classes="data-table",index=False))
    except Exception as e:
        app.logger.exception("Prediction failed")
        return home(f"Prediction failed: {e}")

@app.get("/download-predictions")
def download():
    p=sid()/"predictions.csv"
    if not p.exists(): return home("No prediction file is available yet.")
    return send_file(p,as_attachment=True,download_name="fraud_predictions.csv")

@app.get("/health")
def health(): return {"status":"ok"}
if __name__ == "__main__": app.run(host="0.0.0.0",port=int(os.environ.get("PORT",5100)))
