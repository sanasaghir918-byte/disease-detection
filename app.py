import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

st.title("🏥 AI Disease Detection System")
st.write("768 Asli Patients ke Medical Record par Train kiya gaya AI Model")

# 1. Internet se 768 asli patients ka dataset load karna
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DPF', 'Age', 'Outcome']
data = pd.read_csv(url, names=columns)

# 2. Humare 4 main features aur result alag karna
X = data[['Glucose', 'BloodPressure', 'BMI', 'Age']]
y = data['Outcome']

# 3. Data ko Training (80%) aur Testing (20%) mein baantna
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. AI Model ko train karna
ai_model = RandomForestClassifier(n_estimators=100, random_state=42)
ai_model.fit(X_train, y_train)

# AI ki accuracy check karke screen par dikhana
accuracy = accuracy_score(y_test, ai_model.predict(X_test))
st.info(f"📊 AI Model ki Accuracy: {accuracy * 100:.1f}%")

# 5. User se inputs lena
glucose = st.number_input("Glucose Level (Sugar):", 0, 300, 120)
bp = st.number_input("Blood Pressure (BP):", 0, 200, 70)
bmi = st.number_input("BMI:", 0.0, 70.0, 25.0)
age = st.number_input("Age:", 1, 120, 35)

# 6. Result check karna
if st.button("Check Result"):
    naya_patient = pd.DataFrame([[glucose, bp, bmi, age]], columns=['Glucose', 'BloodPressure', 'BMI', 'Age'])
    result = ai_model.predict(naya_patient)
    
    if result[0] == 1:
        st.error("⚠️ Alert: Diabetes hone ka khatra zyada hai (Positive).")
    else:
        st.success("✅ Safe: Report normal hai, Diabetes ka khatra nahi hai (Negative).")