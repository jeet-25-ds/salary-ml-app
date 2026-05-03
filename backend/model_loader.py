import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_model(model_name):
    if model_name == "linear":
        return joblib.load(os.path.join(BASE_DIR, "../models/linear.pkl"))
    
    elif model_name == "rf":
        return joblib.load(os.path.join(BASE_DIR, "../models/rf.pkl"))
    
    elif model_name == "xgb":
        return joblib.load(os.path.join(BASE_DIR, "../models/xgb.pkl"))
    
    else:
        raise ValueError("Invalid model name")