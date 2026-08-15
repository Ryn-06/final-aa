"""
app/app.py
"""

import os
import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="SIPRE - Predicción Académica", layout="centered")

st.title("🎓 Sistema de Predicción de Riesgo Estudiantil (SIPRE)")
st.write("Ingresa los datos del estudiante para evaluar si se encuentra en riesgo académico.")

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "outputs", "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "outputs", "scaler.pkl")

@st.cache_resource
def cargar_artefactos():
    modelo = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return modelo, scaler

try:
    modelo, scaler = cargar_artefactos()
except Exception:
    st.error("Primero ejecuta `python model/train.py` para generar los artefactos en outputs/.")
    st.stop()

st.subheader("📋 Datos del Estudiante")
col1, col2 = st.columns(2)

with col1:
    studytime = st.slider("Tiempo de estudio semanal (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)", 1, 4, 2)
    failures = st.number_input("Materias reprobadas previas", 0, 4, 0)
    absences = st.number_input("Número de ausencias", 0, 93, 2)

with col2:
    g1 = st.slider("Nota Primer Periodo (G1: 0 - 20)", 0, 20, 12)
    g2 = st.slider("Nota Segundo Periodo (G2: 0 - 20)", 0, 20, 12)

if st.button("Evaluar Riesgo"):
    # Vector de entrada directo
    X_raw = np.array([[studytime, failures, absences, g1, g2]])
    X_scaled = scaler.transform(X_raw)

    # Inferencia pura de la red neuronal
    idx_clase_1 = int(np.where(modelo.classes_ == 1)[0][0])
    prob_riesgo = float(modelo.predict_proba(X_scaled)[0][idx_clase_1])

    st.markdown("---")
    st.subheader("📊 Resultado del Análisis")

    if prob_riesgo >= 0.5:
        st.error(f"**Estado:** EN RIESGO DE REPROBAR ⚠️\n\nProbabilidad de Riesgo: **{prob_riesgo:.1%}**")
    else:
        st.success(f"**Estado:** SIN RIESGO (APROBADO) ✅\n\nProbabilidad de Riesgo: **{prob_riesgo:.1%}** (Probabilidad de Aprobación: **{(1 - prob_riesgo):.1%}**)")