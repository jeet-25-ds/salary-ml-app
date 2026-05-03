import streamlit as st
import requests
import pandas as pd
import os



@st.cache_data
def load_job_titles():
    BASE_DIR = os.path.dirname(os.path.dirname(__file__))  
    file_path = os.path.join(BASE_DIR, "data", "job_salary_prediction_dataset.csv")

    df = pd.read_csv(file_path)
    return sorted(df["job_title"].dropna().unique())

job_titles = load_job_titles()

st.set_page_config(page_title="Salary Predictor", layout="wide")

# ---------------- Sidebar ----------------
st.sidebar.title("⚙️ Model Selection")

model_mode = st.sidebar.radio(
    "Choose Prediction Mode:",
    ["Best Model (Optimized)", "Compare All Models"]
)

model_map = {
    "Best Model (Optimized)": "linear",
    "Compare All Models": "all"
}

model = model_map[model_mode]

st.sidebar.button("Get Salary Estimates")

# ---------------- Main Title ----------------
st.title("💼 Job Salary Prediction Portal")

st.markdown("### Enter Your Job Details")

# ---------------- Input Layout ----------------
col1, col2, col3 = st.columns(3)

with col1:
    job_title = st.selectbox(
        "Job Title",
        ["Select Job Title"] + job_titles,
        index=0    
    )
    st.caption(f"{len(job_titles)} job roles available")
    skills = st.number_input("Skills Count", min_value=0, max_value=50)

with col2:
    experience = st.slider("Years of Experience", 0, 30, 0)

    company_size = st.selectbox(
        "Company Size",
        ["", "Small", "Medium", "Large"]
    )

with col3:
    education = st.selectbox(
        "Education Level",
        ["", "Bachelors", "Masters", "PhD"]
    )

    location = st.selectbox(
        "Location",
        ["", "India", "USA", "UK"]
    )

    remote = st.toggle("Remote Work")

# ---------------- Validation ----------------
is_valid = all([
    job_title != "",
    education != "",
    company_size != "",
    location != "",
    experience > 0
])

# ---------------- Predict Button ----------------
predict_btn = st.button("💰 Predict Salary", disabled=not is_valid)

# ---------------- Prediction ----------------
if predict_btn:
    payload = {
        "model": model,
        "features": {
            "job_title": job_title,
            "experience_years": experience,
            "education_level": education,
            "company_size": company_size,
            "location": location,
            "remote_work": "Yes" if remote else "No"
        }
    }

    with st.spinner("Predicting salary..."):
        res = requests.post(
            "http://127.0.0.1:8000/predict",
            json=payload
        )

    if res.status_code == 200:
        response = res.json()

        st.markdown("## 💰 Salary Prediction Results")

        # 🔥 Compare All Models
        if model == "all":
            preds = response["predictions"]

            col1, col2, col3 = st.columns(3)

            def show_metric(col, name, value):
                if value is not None:
                    col.metric(name, f"₹ {round(value, 2)}")
                else:
                    col.error(f"{name} ❌ Failed")

            show_metric(col1, "Linear Regression", preds.get("linear"))
            show_metric(col2, "Random Forest", preds.get("rf"))
            show_metric(col3, "XGBoost", preds.get("xgb"))

            valid_preds = {k: v for k, v in preds.items() if v is not None}

            if valid_preds:
                best_model = max(valid_preds, key=valid_preds.get)
                st.success(f"🏆 Best Model: {best_model.upper()}")

            # 🔥 OPTIONAL (show warning if any model failed)
            if "errors" in response and response["errors"]:
                st.warning("⚠️ Some models failed due to memory or resource limits")

        # ✅ Single Model
        else:
            salary = response["salary"]
            st.success(f"### Estimated Salary: ₹ {salary}")

    else:
        st.error("Something went wrong 🚨")

# ---------------- Warning Message ----------------
if not is_valid:
    st.warning("⚠️ Please fill all required fields to enable prediction.")