from pathlib import Path
import json, joblib, pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def load_data():
    return pd.read_csv(ROOT/'data'/'ai4i2020.csv')

def load_model():
    model=joblib.load(ROOT/'artifacts'/'final_model.joblib')
    meta=json.loads((ROOT/'artifacts'/'model_metadata.json').read_text(encoding='utf-8'))
    return model,meta

def predict_one(model, machine_type, air_temp, process_temp, rpm, torque, wear):
    row=pd.DataFrame([{'Type':machine_type,'Air temperature [K]':air_temp,
      'Process temperature [K]':process_temp,'Rotational speed [rpm]':rpm,
      'Torque [Nm]':torque,'Tool wear [min]':wear}])
    if hasattr(model, "predict_proba"):
        score = float(model.predict_proba(row)[0, 1])
    else:
        # Transformation logistique d'une marge SVM pour fournir un score d'interface.
        # Ce score n'est pas une probabilité calibrée.
        margin = float(model.decision_function(row)[0])
        score = float(1.0 / (1.0 + __import__("math").exp(-max(min(margin, 30), -30))))
    return score
