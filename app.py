import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load files
try:
    model = joblib.load('asd_model.pkl')
    encoders = joblib.load('encoders.pkl')
    feature_names = joblib.load('features.pkl')
    comparison = joblib.load('comparison.pkl')
except:
    st.error("Pehle 'train_model.py' run karein!")

# --- THEME CONFIGURATION ---
st.set_page_config(page_title="ASD Expert System", layout="wide")

# Custom CSS: Black Button with White Text & Dark Theme
st.markdown("""
    <style>
    .stApp {
        background-color: #000000;
        color: #ffffff;
    }
    /* Button Styling: Black Background, White Text */
    div.stButton > button:first-child {
        background-color: #000000 !important;
        color: #ffffff !important;
        border: 2px solid #ffffff !important;
        font-weight: bold;
        width: 100%;
        height: 3em;
        transition: 0.3s;
    }
    /* Button Hover effect */
    div.stButton > button:first-child:hover {
        background-color: #ffffff !important;
        color: #000000 !important;
    }
    h1, h2, h3 { color: #00f2ff !important; }
    .stSelectbox label, .stSlider label { color: #ffffff !important; }
    </style>
    """, unsafe_allow_html=True)

st.title("🧩 Child Autism Screening & Therapy Advisor")

# Sidebar Comparison
st.sidebar.header("📊 ML Comparison")
comp_df = pd.DataFrame(list(comparison.items()), columns=['Model', 'Accuracy'])
st.sidebar.table(comp_df)

# --- FORM SECTION ---
q_map = {"Yes": 1, "No": 0}

with st.form("asd_form"):
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Behavioral Assessment")
        a1 = st.selectbox("A1: Does the child look when called?", ["Yes", "No"])
        a2 = st.selectbox("A2: Is eye contact easy?", ["Yes", "No"])
        a3 = st.selectbox("A3: Does the child point to objects?", ["Yes", "No"])
        a4 = st.selectbox("A4: Does the child share interests?", ["Yes", "No"])
        a5 = st.selectbox("A5: Does the child pretend play?", ["Yes", "No"])
        a6 = st.selectbox("A6: Follow your gaze?", ["Yes", "No"])
        a7 = st.selectbox("A7: Comfort others?", ["Yes", "No"])
        a8 = st.selectbox("A8: First words late?", ["Yes", "No"])
        a9 = st.selectbox("A9: Simple gestures?", ["Yes", "No"])
        a10 = st.selectbox("A10: Staring blankly?", ["Yes", "No"])

    with col2:
        st.subheader("Child Profile")
        age = st.slider("Age", 4, 11, 6)
        gender = st.selectbox("Gender", ["m", "f"])
        jaundice = st.selectbox("Jaundice history?", ["yes", "no"])
        autism = st.selectbox("Family History of PDD?", ["yes", "no"])
        eth = st.selectbox("Ethnicity", ['Asian', 'White-European', 'Middle Eastern ', 'Others', 'Black', 'South Asian'])
        country = st.selectbox("Country", ['Pakistan', 'India', 'United States', 'Others'])

    submit = st.form_submit_button("RUN ANALYSIS & GET THERAPY")

if submit:
    # 1. SCORING LOGIC (AQ-10 Standard)
    # Point tab milta hai jab behavior 'Missing' ho (yani social sawal pe "No")
    score = 0
    if a1 == "No": score += 1
    if a2 == "No": score += 1
    if a3 == "No": score += 1
    if a4 == "No": score += 1
    if a5 == "No": score += 1
    if a6 == "No": score += 1
    if a7 == "No": score += 1
    if a9 == "No": score += 1
    if a8 == "Yes": score += 1
    if a10 == "Yes": score += 1

    # 2. ML Prediction
    m_map = {"Yes": 1, "No": 0}
    input_data = {
        'A1_Score': m_map[a1], 'A2_Score': m_map[a2], 'A3_Score': m_map[a3], 
        'A4_Score': m_map[a4], 'A5_Score': m_map[a5], 'A6_Score': m_map[a6],
        'A7_Score': m_map[a7], 'A8_Score': m_map[a8], 'A9_Score': m_map[a9], 
        'A10_Score': m_map[a10], 'age': age, 'gender': gender, 'ethnicity': eth,
        'jundice': jaundice, 'austim': autism, 'contry_of_res': country,
        'used_app_before': 'no', 'age_desc': '4-11 years', 'relation': 'Parent'
    }
    
    input_df = pd.DataFrame([input_data])
    for col, le in encoders.items():
        if col in input_df.columns:
            try: input_df[col] = le.transform(input_df[col])
            except: input_df[col] = 0

    pred = model.predict(input_df[feature_names])[0]

    # --- RESULT & THERAPY DISPLAY ---
    st.divider()
    
    # Result condition (Medical score 6+ means ASD Traits)
    if score >= 6 or pred == 1:
        st.error(f"### ⚠️ Result: ASD Traits Detected (Score: {score}/10)")
        
        st.header("🎯 Personalized Therapy Plan")
        
        
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            if a2 == "No" or a8 == "Yes":
                st.info("🗣️ **Speech Therapy**: Recommended for eye contact and verbal communication.")
            if a1 == "No" or a3 == "No":
                st.info("🤝 **Social Skills Training**: Focusing on joint attention and social response.")
        
        with t_col2:
            if a10 == "Yes" or a5 == "No":
                st.info("🎨 **Occupational Therapy**: Recommended for sensory play and repetitive behaviors.")
            st.info("🧠 **ABA Therapy**: Behavior analysis and reinforcement techniques.")
    else:
        st.success(f"### ✅ Result: No Significant ASD Traits (Score: {score}/10)")
        st.write("Keep engaging the child in interactive play and social activities.")