import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.title("AI-Based Disease Detection System (Diabetes)")
st.write("Enter the patient's medical report values below to predict the risk of diabetes.")

@st.cache_resource
def train_model():
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    data = pd.read_csv(url, names=columns)
    
    X = data[['Glucose', 'BloodPressure', 'BMI', 'Age']]
    y = data['Outcome']
    
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    return model

model = train_model()

glucose = st.number_input("Glucose Level (mg/dL):", min_value=0, max_value=300, value=120)
bp = st.number_input("Blood Pressure (mm Hg):", min_value=0, max_value=200, value=70)
bmi = st.number_input("Body Mass Index (BMI):", min_value=0.0, max_value=70.0, value=25.0)
age = st.number_input("Age (Years):", min_value=1, max_value=120, value=35)

if st.button("Check Result"):
    prediction = model.predict([[glucose, bp, bmi, age]])
    
    if prediction[0] == 1:
        st.error("High Risk: Positive for Diabetes. Please consult a doctor.")
    else:
        st.success("Low Risk: Report is normal. Negative for Diabetes.")
