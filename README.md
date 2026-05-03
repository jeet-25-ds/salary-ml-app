# 💼 Job Salary Prediction System

### 🚀 End-to-End ML Project (EDA → Models → FastAPI → Streamlit)

---

## 📌 Project Overview

This project is a **complete Machine Learning pipeline** that predicts job salaries based on multiple factors like experience, job role, education, and company details.

It includes:

* 📊 Data Analysis (EDA)
* 🧠 Multiple ML Models
* ⚙️ Backend API using FastAPI
* 🎨 Interactive UI using Streamlit
* 🔁 Real-time prediction + model comparison

---

## 🧠 Problem Statement

Predict the **salary of a job role** based on features such as:

* Job Title
* Experience Years
* Education Level
* Company Size
* Location
* Remote Work

---

## 📊 Dataset

* File: `job_salary_prediction_dataset.csv`
* Target Variable: **salary**

### Key Features:

* job_title
* experience_years
* education_level
* company_size
* location
* remote_work
* certifications
* industry

---

## 🔍 Exploratory Data Analysis (EDA)

Performed detailed analysis using pandas and matplotlib.

### 📌 Key Steps:

* Salary distribution (KDE + histogram)
* Job-wise average salary comparison
* Feature-wise salary impact visualization
* Correlation analysis (numerical features)
* ANOVA test for categorical features

### 📌 Key Insights (from your analysis):

* ✅ Job title strongly affects salary
* ✅ Experience has strong positive impact
* ✅ Education level influences salary
* ✅ Company size & location have moderate effect
* ❌ Industry has low/no impact
* ❌ Certifications have low impact
* ❌ Remote work has minimal effect

👉 Based on this:

```text
Dropped features:
- industry
- certifications
```

---

## ⚙️ Data Preprocessing

* One-hot encoding using:

```python
pd.get_dummies(X, drop_first=True)
```

* Train-Test Split:

```python
test_size = 0.2
```

* Log transformation applied for Linear Regression:

```python
y_train_log = np.log(y_train)
```

---

## 🧠 Models Used

| Model                   | Purpose               |
| ----------------------- | --------------------- |
| Linear Regression (Log) | Handles skewed salary |
| Ridge                   | Regularization        |
| Lasso                   | Feature selection     |
| Random Forest           | Ensemble learning     |
| Decision Tree           | Baseline tree         |
| Gradient Boosting       | Boosting              |
| XGBoost                 | Optimized boosting    |

---

## 📈 Model Evaluation

Metrics used:

* R² Score
* RMSE

```python
def evaluate_model(name, y_test, y_pred):
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
```

---

## 🏆 Best Model

* Best model selected based on **highest R²**
* In this project:

👉 **XGBoost performed best**

---

## 💾 Model Saving

```python
joblib.dump(linear_log_model, "models/linear_log.pkl")
joblib.dump(rf_model, "models/rf.pkl")
joblib.dump(xgb_model, "models/xgb.pkl")
```

---

# ⚙️ Backend (FastAPI)

## 📌 Features

* REST API for predictions
* Supports:

  * Single model prediction
  * Multi-model comparison
  * Fault tolerance (handles model failure)

---

## 📡 API Endpoint

```http
POST /predict
```

---

## 📥 Example Request

```json
{
  "model": "xgb",
  "features": {
    "job_title": "Data Scientist",
    "experience_years": 3,
    "education_level": "Masters",
    "company_size": "Medium",
    "location": "India",
    "remote_work": "Yes"
  }
}
```

---

## 🔁 Backend Flow

```
Input JSON
   ↓
Convert to DataFrame
   ↓
Preprocessing (encoding + column alignment)
   ↓
Model Prediction
   ↓
Return result
```

---

# 🎨 Frontend (Streamlit)

## 📌 Features

* Interactive UI
* Dynamic dropdowns (from dataset)
* Two modes:

  * Best Model (Optimized)
  * Compare All Models
* Real-time prediction
* Error handling (model failure)

---

## 🖥️ UI Workflow

```
User Input
   ↓
Send request to FastAPI
   ↓
Receive prediction
   ↓
Display results
```

---

# 📸 How to Add Screenshots (IMPORTANT)

## 🔥 Step 1: Create folder

```bash
assets/
```

---

## 🔥 Step 2: Add images

Example:

```
assets/
   ui_home.png
   ui_compare.png
```

---

## 🔥 Step 3: Add in README

```md
## 📸 UI Preview

### 🏠 Home Page
![Home UI](assets/ui_home.png)

### 📊 Model Comparison
![Compare UI](assets/ui_compare_models.png)
```

---

# 🏗️ Project Structure

```
salary-ml-app/
│
├── backend/        # FastAPI API
├── frontend/       # Streamlit UI
├── ml/             # Training & preprocessing
├── models/         # Saved models
├── data/           # Dataset
├── assets/         # Screenshots
└── README.md
```

---

# ▶️ How to Run

## 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

## 2️⃣ Start backend

```bash
cd backend
uvicorn app:app --reload
```

---

## 3️⃣ Run frontend

```bash
cd frontend
streamlit run app.py
```

---

# 🔥 Key Highlights

* ✅ End-to-end ML system
* ✅ Multiple model comparison
* ✅ Fault-tolerant backend
* ✅ Real-time predictions
* ✅ Clean modular architecture

---

# 🚀 Future Improvements

* 📊 Add model performance dashboard
* 📈 Feature importance visualization
* 🌐 Deploy to cloud
* 🔍 Hyperparameter tuning

---

# 👨‍💻 Author

**Jeet**
ML Enthusiast 🚀

---
