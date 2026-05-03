import pandas as pd
import joblib

def load_and_preprocess(path):
    df = pd.read_csv(path)

    # Drop unwanted columns
    df = df.drop(columns=['industry','certifications'])

    X = df.drop("salary", axis=1)
    y = df["salary"]

    # Encoding
    X = pd.get_dummies(X, drop_first=True)

    return X, y

def preprocess_input(df):
    df = pd.get_dummies(df)

    model_columns = joblib.load("../models/columns.pkl")

    for col in model_columns:
        if col not in df.columns:
            df[col] = 0

    df = df[model_columns]

    return df
