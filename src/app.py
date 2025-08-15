import streamlit as st
from src.data_ingestion import simulate_stream
from src.rag_pipeline import setup_vector_store, retrieve_answer
from src.predictive_model import train_predictive_model
from src.anomaly_detection import detect_anomaly
import pandas as pd
import numpy as np

# Load docs
docs = open("data/maintenance_manual.txt").read().split("\n\n")
docs += open("data/building_specifications.txt").read().split("\n\n")
collection = setup_vector_store(docs)

# Train model
model = train_predictive_model("data/sample_sensor_data.csv")
df = pd.read_csv("data/sample_sensor_data.csv")
energy_mean, energy_std = np.mean(df['energy_usage']), np.std(df['energy_usage'])

st.title("🏢 IoT RAG for Smart Buildings")

query = st.text_input("Ask about maintenance or building specs:")
if query:
    answers = retrieve_answer(query, collection)
    st.write("📄 Relevant Docs:", answers)

st.subheader("🔴 Live Sensor Feed")
for reading in simulate_stream("data/sample_sensor_data.csv", interval=1):
    st.write(reading)
    prediction = model.predict([[reading['temperature'], reading['humidity'], reading['vibration'], reading['energy_usage']]])
    if prediction[0] == 1:
        st.warning("⚠ Predictive Maintenance Alert!")
    if detect_anomaly(reading['energy_usage'], energy_mean, energy_std):
        st.error("🚨 Anomaly Detected in Energy Usage!")
