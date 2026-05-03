import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from preprocess import load_and_preprocess
from evaluate import evaluate_model


# ==============================
# LOAD DATA
# ==============================
X, y = load_and_preprocess("../data/job_salary_prediction_dataset.csv")


# ==============================
# SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


results = []


# ==============================
# LINEAR LOG
# ==============================
linear = LinearRegression()
y_train_log = np.log(y_train)

linear.fit(X_train, y_train_log)

y_pred_linear = np.exp(linear.predict(X_test))
results.append(evaluate_model("Linear_Log", y_test, y_pred_linear))


# ==============================
# RIDGE
# ==============================
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
results.append(evaluate_model("Ridge", y_test, ridge.predict(X_test)))


# ==============================
# LASSO
# ==============================
lasso = Lasso(alpha=0.1)
lasso.fit(X_train, y_train)
results.append(evaluate_model("Lasso", y_test, lasso.predict(X_test)))


# ==============================
# RANDOM FOREST
# ==============================
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
results.append(evaluate_model("RF", y_test, rf.predict(X_test)))


# ==============================
# DECISION TREE
# ==============================
dt = DecisionTreeRegressor(max_depth=5, random_state=42)
dt.fit(X_train, y_train)
results.append(evaluate_model("DT", y_test, dt.predict(X_test)))


# ==============================
# GRADIENT BOOST
# ==============================
gbr = GradientBoostingRegressor(n_estimators=100)
gbr.fit(X_train, y_train)
results.append(evaluate_model("GBR", y_test, gbr.predict(X_test)))


# ==============================
# XGBOOST
# ==============================
xgb = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4
)
xgb.fit(X_train, y_train)
results.append(evaluate_model("XGB", y_test, xgb.predict(X_test)))


# ==============================
# RESULTS
# ==============================
results_df = pd.DataFrame(results)
print(results_df.sort_values(by="r2", ascending=False))


# ==============================
# SAVE MODELS
# ==============================
os.makedirs("../models", exist_ok=True)

joblib.dump(linear, "../models/linear.pkl")
joblib.dump(rf, "../models/rf.pkl")
joblib.dump(xgb, "../models/xgb.pkl")
joblib.dump(X_train.columns, "../models/columns.pkl")  # ✅ NEW

print("Models saved!")
