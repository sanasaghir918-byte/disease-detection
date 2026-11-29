import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Page Configuration
st.set_page_config(page_title="Multi-Disease AI System", layout="centered")

# Sidebar Menu for Selecting Disease
st.sidebar.title("Navigation Menu")
selected_disease = st.sidebar.selectbox(
    "Choose a Disease to Predict:",
    ["Diabetes Prediction", "Heart Disease Prediction", "Breast Cancer Prediction"]
)

# ==========================================
# 1. DIABETES PREDICTION MODEL & UI
# ==========================================
@st.cache_resource
def load_diabetes_model():
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DPF', 'Age', 'Outcome']
    df = pd.read_csv(url, names=cols)
    X = df[['Glucose', 'BloodPressure', 'BMI', 'Age']]
    y = df['Outcome']
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    return model

# ==========================================
# 2. HEART DISEASE PREDICTION MODEL & UI
# ==========================================
@st.cache_resource
def load_heart_model():
    url = "https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv"
    df = pd.read_csv(url)
    X = df[['age', 'trestbps', 'chol', 'thalach']]
    y = df['target']
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    return model

# ==========================================
# 3. BREAST CANCER PREDICTION MODEL & UI
# ==========================================
@st.cache_resource
def load_cancer_model():
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    X = df[['mean radius', 'mean texture', 'mean perimeter', 'mean area']]
    y = data.target # 0 = Malignant (Cancer), 1 = Benign (Safe)
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    return model

# ==========================================
# DISPLAY SELECTED PAGE
# ==========================================
if selected_disease == "Diabetes Prediction":
    st.title("Diabetes Detection System")
    st.write("Enter patient details below to check Diabetes risk:")
    
    model = load_diabetes_model()
    
    glucose = st.number_input("Glucose Level (mg/dL):", 0, 300, 120)
    bp = st.number_input("Blood Pressure (mm Hg):", 0, 200, 70)
    bmi = st.number_input("Body Mass Index (BMI):", 0.0, 70.0, 25.0)
    age = st.number_input("Age (Years):", 1, 120, 35)
    
    if st.button("Predict Diabetes"):
        res = model.predict([[glucose, bp, bmi, age]])
        if res[0] == 1:
            st.error("High Risk: Positive for Diabetes. Please consult a doctor.")
        else:
            st.success("Low Risk: Negative for Diabetes. Report looks normal.")

elif selected_disease == "Heart Disease Prediction":
    st.title("Heart Disease Detection System")
    st.write("Enter cardiovascular report details below:")
    
    model = load_heart_model()
    
    age = st.number_input("Age (Years):", 1, 120, 45)
    bp = st.number_input("Resting Blood Pressure (mm Hg):", 50, 250, 120)
    chol = st.number_input("Serum Cholesterol (mg/dL):", 100, 600, 200)
    thalach = st.number_input("Maximum Heart Rate Achieved:", 50, 250, 150)
    
    if st.button("Predict Heart Disease"):
        res = model.predict([[age, bp, chol, thalach]])
        if res[0] == 1:
            st.error("High Risk: Signs of Heart Disease detected. Please consult a cardiologist.")
        else:
            st.success("Low Risk: Heart parameters look normal.")

elif selected_disease == "Breast Cancer Prediction":
    st.title("Breast Cancer Detection System")
    st.write("Enter cell nuclei measurements from biopsy report:")
    
    model = load_cancer_model()
    
    radius = st.number_input("Mean Radius:", 0.0, 50.0, 14.0)
    texture = st.number_input("Mean Texture:", 0.0, 50.0, 19.0)
    perimeter = st.number_input("Mean Perimeter:", 0.0, 250.0, 90.0)
    area = st.number_input("Mean Area:", 0.0, 2500.0, 600.0)
    
    if st.button("Predict Breast Cancer"):
        res = model.predict([[radius, texture, perimeter, area]])
        if res[0] == 0:
            st.error("High Risk: Malignant Tumor detected (Positive). Immediate medical consultation advised.")
        else:
            st.success("Low Risk: Benign (Non-cancerous / Safe).")
