import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from train_model import train_and_save

st.set_page_config(page_title="Railway Delay Intelligence", page_icon="🚆", layout="wide")
st.markdown("""
<style>
.main {background:#f7f9fc;}
.block-container {padding-top:2rem; padding-bottom:2rem;}
.hero {padding:1.4rem 1.6rem; border-radius:18px; background:linear-gradient(120deg,#10243a,#1d4967); color:white; margin-bottom:1.2rem;}
.hero h1 {color:white; margin:0 0 .35rem 0;}
.hero p {color:#d9e7f3; margin:0;}
div[data-testid="stMetric"] {background:white; border:1px solid #e5eaf0; padding:15px; border-radius:14px;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Training and preparing the machine-learning model. This may take a minute...")
def get_assets():
    model_file = Path("final_train_delay_model.pkl")
    meta_file = Path("model_metadata.pkl")
    if model_file.exists() and meta_file.exists():
        return joblib.load(model_file), joblib.load(meta_file)
    model, metadata, _ = train_and_save()
    return model, metadata

try:
    model, metadata = get_assets()
except Exception as e:
    st.error("The ML model could not be prepared. Check the app logs and dependencies.")
    st.exception(e)
    st.stop()

st.markdown("""
<div class="hero">
  <h1>🚆 Railway Delay Intelligence</h1>
  <p>Machine Learning based train delay risk prediction and decision-support dashboard</p>
</div>
""", unsafe_allow_html=True)

st.caption("Academic demonstration built from a 5,000-record synthetic railway dataset. It is not connected to live Indian Railways systems.")

tab1, tab2, tab3 = st.tabs(["🔮 Predict Delay", "📊 Model Insights", "ℹ️ Project Details"])

with tab1:
    st.subheader("Enter journey conditions")
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            route = st.selectbox("Railway Route", ["Mumbai-Delhi", "Mumbai-Pune", "Delhi-Kolkata", "Chennai-Bangalore", "Mumbai-Ahmedabad"])
            train_type = st.selectbox("Train Type", ["Express", "Passenger", "Superfast"])
            season = st.selectbox("Season", ["Summer", "Winter", "Monsoon"])
            weather = st.selectbox("Weather", ["Clear", "Rain", "Fog", "Heavy Rain"])
        with c2:
            congestion = st.selectbox("Railway Congestion", ["Low", "Medium", "High"])
            maintenance = st.selectbox("Maintenance", ["No", "Yes"])
            temperature = st.slider("Temperature (°C)", 5, 41, 25)
            previous_delay = st.slider("Previous Station Delay (minutes)", 0, 90, 10)
        with c3:
            distance_remaining = st.slider("Distance Remaining (km)", 10, 799, 200)
            scheduled_hour = st.slider("Scheduled Departure Hour", 0, 23, 12)
            st.write("")
            st.write("")
            submitted = st.form_submit_button("Predict Train Delay", type="primary", use_container_width=True)

    if submitted:
        delay_category = "Low" if previous_delay <= 10 else ("Medium" if previous_delay <= 30 else "High")
        winter_fog = int(season == "Winter" and weather == "Fog")
        row = pd.DataFrame([{
            "Route": route,
            "Train_Type": train_type,
            "Season": season,
            "Weather": weather,
            "Congestion": congestion,
            "Temperature": temperature,
            "Previous_Delay": previous_delay,
            "Maintenance": maintenance,
            "Distance_Remaining": distance_remaining,
            "Scheduled_Hour": scheduled_hour,
            "Winter_Fog": winter_fog,
            "Previous_Delay_Category": delay_category
        }])
        probability = float(model.predict_proba(row)[0][1])
        threshold = float(metadata["threshold"])
        delayed = probability >= threshold

        st.divider()
        st.subheader("Prediction result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Delay Probability", f"{probability*100:.1f}%")
        m2.metric("Decision Threshold", f"{threshold*100:.0f}%")
        m3.metric("Model", metadata["model_name"])
        if delayed:
            st.error("⚠️ Higher delay risk predicted")
        else:
            st.success("✅ Lower delay risk predicted")
        st.progress(min(max(probability, 0.0), 1.0))
        risk_factors = []
        if previous_delay > 30: risk_factors.append("High previous station delay")
        if weather in ["Fog", "Heavy Rain"]: risk_factors.append("Adverse weather condition")
        if congestion == "High": risk_factors.append("High railway congestion")
        if maintenance == "Yes": risk_factors.append("Scheduled maintenance")
        if not risk_factors: risk_factors.append("No major risk factor identified from the selected inputs")
        st.markdown("**Potential contributing factors**")
        for factor in risk_factors:
            st.write("• " + factor)
        st.info("This result is a model-based academic prediction from synthetic data, not an official train status or guaranteed forecast.")

with tab2:
    st.subheader("Model validation comparison")
    comparison = pd.DataFrame(metadata["comparison"])
    st.dataframe(comparison.style.format({"Precision":"{:.3f}", "Recall":"{:.3f}", "F1 Score":"{:.3f}", "PR-AUC":"{:.3f}"}), use_container_width=True, hide_index=True)
    st.bar_chart(comparison.set_index("Model")[["PR-AUC", "F1 Score"]])
    a,b,c = st.columns(3)
    a.metric("Training records", metadata["train_records"])
    b.metric("Validation records", metadata["validation_records"])
    c.metric("Test records", metadata["test_records"])
    st.metric("Held-out test PR-AUC", f"{metadata['test_pr_auc']:.3f}")
    st.caption("The model is selected using validation PR-AUC. The decision threshold is selected using validation F1 score. The held-out test set is used for final PR-AUC reporting.")

with tab3:
    st.subheader("Project workflow")
    st.markdown("""
    1. Generate a reproducible synthetic railway dataset (5,000 records).
    2. Create delay minutes from previous delay, weather, congestion, maintenance and random noise.
    3. Define the binary target: delayed when delay minutes exceed 30.
    4. Engineer Winter_Fog and Previous_Delay_Category features.
    5. Preprocess numerical and categorical columns using StandardScaler and OneHotEncoder.
    6. Compare Logistic Regression, Random Forest and XGBoost (when available).
    7. Select the model using validation PR-AUC and tune the decision threshold using validation F1.
    8. Predict delay risk through this Streamlit interface.
    """)
    st.warning("Dataset limitation: the notebook creates synthetic records. For real-world deployment, replace it with a suitable verified railway dataset and retrain the model.")
    st.write("**Target definition:** Delay_Minutes > 30 means Delayed; otherwise On Time.")
    st.write("**Selected model:**", metadata["model_name"])
    st.write("**Selected threshold:**", metadata["threshold"])
