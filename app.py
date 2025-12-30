import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

st.set_page_config(page_title="Machine Health Monitoring", layout="wide")

st.title("⚙️ Industrial IoT Machine Health Monitoring (AI Powered)")
st.write("Upload sensor data and AI will detect anomalies (machine faults).")

uploaded = st.file_uploader("Upload CSV Sensor File", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)
    st.subheader("📌 Raw Data Preview")
    st.dataframe(df.head())

    model = IsolationForest(contamination=0.05)
    model.fit(df)
    df["Health_Status"] = model.predict(df)

    df["Health_Status"] = df["Health_Status"].replace({1:"Healthy", -1:"Faulty"})

    faulty_count = (df["Health_Status"] == "Faulty").sum()

    st.subheader("📊 Machine Health Result")
    st.write(f"Faulty Readings Detected: {faulty_count}")

    st.subheader("📉 Visualization")
    st.line_chart(df.iloc[:,0])

    st.success("Analysis Complete ✅")
else:
    st.info("Please upload sensor CSV file to continue.")
