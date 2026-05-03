import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import pandas as pd
from ml.preprocess import preprocess_input
from model_loader import load_model
#from model_loader import models
import numpy as np


def predict_salary(data):
    model_name = data["model"]

    df = pd.DataFrame([data["features"]])
    df_processed = preprocess_input(df)

    # 🔥 Compare all models
    if model_name == "all":
        results = {}
        errors = {}

        for name in ["linear", "rf", "xgb"]:
            try:
                model = load_model(name)

                pred = model.predict(df_processed)

                if name == "linear":
                    pred = np.exp(pred)

                results[name] = float(pred[0])

            except Exception as e:
                errors[name] = str(e)   # store error
                results[name] = None    # mark as failed

        return {
            "predictions": results,
            "errors": errors
        }

    # ✅ Single model
    model = load_model(model_name)

    pred = model.predict(df_processed)

    if model_name == "linear":
        pred = np.exp(pred)

    return {"salary": float(pred[0])}