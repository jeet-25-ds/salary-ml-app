import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
import joblib
import os


data = pd.read_csv('job_salary_prediction_dataset.csv')
data.head()
data.describe(percentiles=[.9,.95,.99])
data.plot(kind='kde',y='salary')
data.info()
#1. How many job titles are there?
#2. What are the minimum and maximum experience level?
#3. What is the highest education level?
#4. How many skills does the person have?
#5. What is the industry type of the job? - same job can have multiple industry
#6. What is the location of the job? (probably country)
#7. How many certifications does he have?
#8. Whether the work type is remote, hybrid or office location
temp = data.groupby('job_title')['salary'].mean().reset_index()
temp.plot(kind='bar',x='job_title',y='salary')
data.select_dtypes(include='int').columns
def plot_data(data:pd.DataFrame,x:str,y:str='salary'):
    if x in data.columns:
        _ = data.groupby(x)[y].mean().reset_index()
        _.plot(kind='bar',x=x,y=y)
        plt.title(f'distribution of {x}')
    else:
        print(f'no column like {x}')
    return 0

for i in data.columns:
    plot_data(data,i)


#We have found
#1. Job title has some effect on avg salary
#2. Experiecnce years has some effect on avg salary
#3. Education level has some effect on avg salary
#4. Skill count also have some effect on avg salary
#5. Industry has very low/no effect on avg salary
#6. Company size has moderate effect on avg salary
#7. Location has moderate effect on avg salary
#8. remote_work has very low/no effect on avg salary
#9. Certifications has no/low effect on avg salry

data.select_dtypes(include='int').corr()

data.plot(kind='hist',y='salary')

cat_cols = ['job_title','education_level','industry','company_size','location','remote_work']

from scipy.stats import f_oneway

for col in cat_cols:
    groups = [data[data[col]==cat]['salary'] for cat in data[col].unique()]
    _, p = f_oneway(*groups)
    print(f"{col}: p-value = {p}")

#Now we have,
#1. corelation matrix for checking numerical columns relationship with target variable
#2. annova test for checking categorical col rel with target

#and we see no relation between industry nd salary nd also certification and salary
#so we can drop industry and certification

data = data.drop(columns=['industry','certifications'])

#now we see our salary column range is so high like 30000 to 350000
#so we have to log transform the salary because it handles skewness, makes relationship more linear

#but we want to train our model with both with log and without log 
#so we copy the dataset and do this with both
#before that we want to see is salary vs experience curve if it really linear relation or curve shown on plot,
#if salary vs experience scatter plot become curve then log transform is mandatory for become linearness of data.

#we are plainning to go linear regression because,
#1 data in almost linear if one feature goes up salary also goes up and vive versa
#2 data is not very complex so we are trying to start with linear regression and check accuracy



data.plot(kind='scatter',y='salary',x='experience_years')

df=data.copy()

df.head()

X = df.drop("salary", axis=1)   # change if your target name is different
y = df["salary"]

# 4. ENCODE DATA (IMPORTANT)
# ==============================
X = pd.get_dummies(X, drop_first=True)


# ==============================
# 5. TRAIN TEST SPLIT (ONLY ONCE)
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

def evaluate_model(name, y_test, y_pred):
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"{name} -> R2: {r2:.4f}, RMSE: {rmse:.2f}")
    
    return {"model": name, "r2": r2, "rmse": rmse}


results = []

# 7. LINEAR REGRESSION (LOG)
# ==============================
linear_log_model = LinearRegression()

y_train_log = np.log(y_train)

linear_log_model.fit(X_train, y_train_log)

y_pred_log = linear_log_model.predict(X_test)
y_pred_linear = np.exp(y_pred_log)

results.append(evaluate_model("Linear_Log", y_test, y_pred_linear))

# 8. RIDGE
# ==============================
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train, y_train)

y_pred_ridge = ridge_model.predict(X_test)
results.append(evaluate_model("Ridge", y_test, y_pred_ridge))

# ==============================
# 9. LASSO
# ==============================
lasso_model = Lasso(alpha=0.1)
lasso_model.fit(X_train, y_train)

y_pred_lasso = lasso_model.predict(X_test)
results.append(evaluate_model("Lasso", y_test, y_pred_lasso))

# ==============================
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
results.append(evaluate_model("Random Forest", y_test, y_pred_rf))

# 11. DECISION TREE
# ==============================
dt_model = DecisionTreeRegressor(max_depth=5, random_state=42)

dt_model.fit(X_train, y_train)

y_pred_dt = dt_model.predict(X_test)
results.append(evaluate_model("Decision Tree", y_test, y_pred_dt))

gbr_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)

gbr_model.fit(X_train, y_train)

y_pred_gbr = gbr_model.predict(X_test)
results.append(evaluate_model("Gradient Boosting", y_test, y_pred_gbr))

# ==============================
# 13. XGBOOST (TUNED)
# ==============================
from xgboost import XGBRegressor
xgb_model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

xgb_model.fit(X_train, y_train)

y_pred_xgb = xgb_model.predict(X_test)
results.append(evaluate_model("XGBoost", y_test, y_pred_xgb))

# 14. RESULTS TABLE
# ==============================
results_df = pd.DataFrame(results)

print("\n===== MODEL COMPARISON =====")
print(results_df.sort_values(by="r2", ascending=False))

best_model = results_df.sort_values(by="r2", ascending=False).iloc[0]
print("\nBest Model:", best_model["model"])


import joblib
import os

# ==============================
# 16. SAVE MODELS (FOR BACKEND)
# ==============================
os.makedirs("models", exist_ok=True)

joblib.dump(linear_log_model, "models/linear_log.pkl")
joblib.dump(rf_model, "models/rf.pkl")
joblib.dump(xgb_model, "models/xgb.pkl")

print("\nModels saved successfully!")


this is my full code so according to this tell me what code should put which folder in vs code 








