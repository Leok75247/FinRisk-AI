# ============================================================
# FinRisk AI — Credit Risk Classification using ML Algorithms
# FILE: app.py
# PURPOSE: Streamlit dashboard for real-time credit risk prediction
# DATASET: UCI Credit Approval (690 applicants, 15 features)
# RUN: streamlit run app.py
# BAI602 Machine Learning | VTU Semester 6
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib, os

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="FinRisk AI",
    page_icon="🏦",
    layout="wide"
)

# ── Load Models ──────────────────────────────────────────────
@st.cache_resource
def load_all():
    models = {}
    for name, path in [
        ("Weighted KNN",        "models/knn.pkl"),
        ("Logistic Regression", "models/logistic.pkl"),
        ("Decision Tree",       "models/decision_tree.pkl"),
        ("Naive Bayes",         "models/naive_bayes.pkl"),
    ]:
        if os.path.exists(path):
            models[name] = joblib.load(path)
    scaler        = joblib.load("models/scaler.pkl")         if os.path.exists("models/scaler.pkl")         else None
    feature_names = joblib.load("models/feature_names.pkl")  if os.path.exists("models/feature_names.pkl")  else None
    kmeans        = joblib.load("models/kmeans.pkl")          if os.path.exists("models/kmeans.pkl")          else None
    return models, scaler, feature_names, kmeans

models, scaler, feature_names, kmeans = load_all()
READY = len(models) == 4 and scaler is not None

# ── Credit Score Calculator ───────────────────────────────────
def credit_score(prob_default):
    return max(300, min(850, int(850 - prob_default * 550)))

def score_band(score):
    if score >= 750: return "Excellent 🟢", "green"
    if score >= 670: return "Good 🔵",      "blue"
    if score >= 580: return "Fair 🟡",      "orange"
    return "Poor 🔴",                        "red"

def risk_tier(cluster):
    return {0: ("Low Risk 🟢","green"), 1: ("Medium Risk 🟡","orange"), 2: ("High Risk 🔴","red")}.get(cluster, ("Unknown","gray"))

# ── Sidebar: Input Form ───────────────────────────────────────
st.sidebar.title("🏦 FinRisk AI")
st.sidebar.caption("Credit Risk Classification using ML Algorithms")
st.sidebar.markdown("---")
st.sidebar.subheader("📋 Applicant Details")

# UCI Credit Approval features (A1-A15, anonymized but mapped to real fields)
age           = st.sidebar.slider("Age (years)",                    18, 80,  35)
debt          = st.sidebar.slider("Debt Level",                     0.0, 30.0, 2.0, 0.5)
monthly_inc   = st.sidebar.number_input("Monthly Income ($)",       0, 100000, 3000, 500)
credit_score_inp = st.sidebar.slider("Credit Score (existing)",     0, 100, 50)
employed_yrs  = st.sidebar.slider("Years Employed",                 0, 30, 5)
prior_default = st.sidebar.selectbox("Prior Default?",              ['No', 'Yes'])
employed      = st.sidebar.selectbox("Currently Employed?",         ['Yes', 'No'])
credit_rating = st.sidebar.slider("Credit Rating (internal)",       0, 10, 5)
bank_customer = st.sidebar.selectbox("Existing Bank Customer?",     ['Yes', 'No'])
industry      = st.sidebar.selectbox("Industry",                    ['Services','Retail','Finance','Transport','Other'])
ethnicity     = st.sidebar.selectbox("Education Level",             ['Graduate','Undergraduate','Other'])
yrs_employed2 = st.sidebar.slider("Years at Current Job",           0, 30, 3)
zipcode       = st.sidebar.number_input("Zip Code",                 0, 99999, 10000, 1000)
income        = st.sidebar.number_input("Annual Income ($)",        0, 500000, 40000, 5000)

predict_btn = st.sidebar.button("🔍 Predict Credit Risk", type="primary", use_container_width=True)
st.sidebar.markdown("---")
st.sidebar.caption("BAI602 ML | VTU Semester 6")

# ── Build Input Vector ────────────────────────────────────────
def build_input():
    raw = {
        'A1' : 1 if employed == 'Yes' else 0,
        'A2' : age,
        'A3' : debt,
        'A4' : 1 if bank_customer == 'Yes' else 0,
        'A5' : ['Services','Retail','Finance','Transport','Other'].index(industry),
        'A6' : ['Graduate','Undergraduate','Other'].index(ethnicity),
        'A7' : 1 if prior_default == 'No' else 0,
        'A8' : employed_yrs,
        'A9' : 1 if employed == 'Yes' else 0,
        'A10': credit_rating,
        'A11': 1 if bank_customer == 'Yes' else 0,
        'A12': yrs_employed2,
        'A13': zipcode,
        'A14': income,
        'A15': credit_score_inp,
    }
    # Add engineered features
    raw['debt_to_income']   = raw['A3'] / (raw['A14'] / 12 + 1)
    raw['credit_age_ratio'] = raw['A8'] / (raw['A2'] + 1)

    # Align with trained feature names
    if feature_names:
        for f in feature_names:
            if f not in raw:
                raw[f] = 0
        df_in = pd.DataFrame([raw])[feature_names]
    else:
        df_in = pd.DataFrame([raw])
    return df_in

# ── Main Page ─────────────────────────────────────────────────
st.title("🏦 FinRisk AI")
st.subheader("Credit Risk Classification using ML Algorithms")
st.caption("BAI602 Machine Learning | VTU Semester 6 | Dataset: UCI Credit Approval")
st.markdown("---")

if not READY:
    st.warning("⚠️ Models not found. Run the pipeline first:")
    st.code("python preprocessing.py\npython train_models.py", language="bash")
    st.stop()

# ── Prediction ────────────────────────────────────────────────
if predict_btn:
    with st.spinner("Analysing applicant profile..."):
        df_in     = build_input()
        df_scaled = pd.DataFrame(scaler.transform(df_in), columns=df_in.columns)

        preds, probs = {}, {}
        for name, model in models.items():
            preds[name] = int(model.predict(df_scaled)[0])
            probs[name] = float(model.predict_proba(df_scaled)[0][1])

        avg_prob     = np.mean(list(probs.values()))
        cs           = credit_score(avg_prob)
        s_label, s_color = score_band(cs)
        cluster      = int(kmeans.predict(df_scaled)[0]) if kmeans else 0
        t_label, t_color = risk_tier(cluster)
        decision     = "✅ APPROVED" if avg_prob < 0.5 else "❌ REJECTED"
        d_color      = "green" if avg_prob < 0.5 else "red"

    # Metrics Row
    st.markdown("## 📊 Results")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Default Probability", f"{avg_prob*100:.1f}%")
    c2.metric("Credit Score",        f"{cs}/850")
    c3.metric("Score Band",          s_label)
    c4.metric("Risk Tier",           t_label)

    st.markdown(
        f"<h2 style='text-align:center; color:{d_color}'>{decision}</h2>",
        unsafe_allow_html=True
    )
    st.markdown("---")

    # Individual model results
    st.markdown("### 🤖 Individual Model Predictions")
    cols = st.columns(4)
    module_map = {
        "Weighted KNN"       : "Module 3",
        "Logistic Regression": "Module 3",
        "Decision Tree"      : "Module 4",
        "Naive Bayes"        : "Module 4",
    }
    for idx, (name, pred) in enumerate(preds.items()):
        verdict = "Approved ✅" if pred == 0 else "Rejected ❌"
        color   = "green"      if pred == 0 else "red"
        with cols[idx]:
            st.markdown(f"**{name}**")
            st.caption(f"*{module_map[name]}*")
            st.markdown(f"<span style='color:{color}; font-weight:bold'>{verdict}</span>",
                        unsafe_allow_html=True)
            st.progress(float(probs[name]))
            st.caption(f"Default prob: {probs[name]*100:.1f}%")

    st.markdown("---")

    # Credit Score bar
    st.markdown("### 💳 Credit Score")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 1))
    ax.barh([''], [cs - 300], left=300, color=s_color, height=0.5)
    ax.barh([''], [850 - cs], left=cs,  color='#eeeeee', height=0.5)
    ax.set_xlim(300, 850)
    ax.axvline(cs, color='black', linestyle='--', linewidth=1.5)
    ax.set_title(f"Credit Score: {cs}/850 — {s_label}")
    ax.set_xlabel("Score Range (300–850)")
    st.pyplot(fig)
    plt.close()

    # Summary table
    st.markdown("### 📋 Summary")
    st.table(pd.DataFrame({
        "Attribute"  : ["Credit Score", "Score Band", "Risk Tier", "Default Probability", "Decision"],
        "Value"      : [f"{cs}/850", s_label, t_label, f"{avg_prob*100:.1f}%", decision]
    }))

else:
    # Welcome Screen
    st.markdown("### 👈 Fill in applicant details on the left and click **Predict Credit Risk**")
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### 📥 Input")
        st.write("Enter applicant details: age, income, debt, employment, credit history")
    with c2:
        st.markdown("#### 🤖 ML Models")
        st.write("4 BAI602-syllabus algorithms analyse the profile simultaneously")
    with c3:
        st.markdown("#### 📊 Output")
        st.write("Get default probability, credit score (300–850), risk tier, and final decision")

    st.markdown("---")
    st.markdown("### 🔬 Algorithms (BAI602 Syllabus)")
    st.table(pd.DataFrame({
        "Algorithm"     : ["Weighted KNN", "Logistic Regression", "Decision Tree + Pruning", "Naïve Bayes", "K-Means Clustering"],
        "Module"        : ["Module 3", "Module 3", "Module 4", "Module 4", "Module 5"],
        "Role"          : [
            "Find similar applicant profiles",
            "Primary binary classifier",
            "Explainable approval/rejection rules",
            "Probabilistic risk scoring",
            "Segment applicants into risk tiers"
        ]
    }))

    st.markdown("---")
    st.markdown("### 📈 Model Evaluation Reports")
    if os.path.exists("reports/roc_curves.png"):
        c1, c2 = st.columns(2)
        c1.image("reports/roc_curves.png",         caption="ROC Curves — All Models")
        c2.image("reports/confusion_matrices.png",  caption="Confusion Matrices — All Models")
        st.image("reports/model_comparison.png",    caption="Model Accuracy Comparison")