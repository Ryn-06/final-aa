"""
app/app.py

App interactiva con Streamlit. Permite configurar el perfil de un
estudiante y ver la predicción de riesgo en tiempo real usando el
modelo ya entrenado (model.h5).

Para correrla:
    streamlit run app/app.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from pipeline.preprocess import FEATURE_COLUMNS, preparar_pipeline_completo

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
RUTA_MODELO = os.path.join(BASE_DIR, "outputs", "model.h5")
RUTA_CSV = os.path.join(BASE_DIR, "data", "student-mat.csv")

st.set_page_config(page_title="SIPRE, Predicción de Riesgo Estudiantil", page_icon="🎓", layout="centered")


@st.cache_resource
def cargar_modelo_y_scaler():
    """Carga el modelo entrenado y recalcula el StandardScaler con los
    mismos datos usados en el entrenamiento."""
    if not os.path.exists(RUTA_MODELO):
        return None, None

    modelo = tf.keras.models.load_model(RUTA_MODELO)
    datos = preparar_pipeline_completo(RUTA_CSV)
    scaler = datos["scaler"]
    return modelo, scaler


@st.cache_data
def perfil_del_dataset():
    """Calcula un resumen del dataset: registros, campos, tipos y nulos."""
    df = pd.read_csv(RUTA_CSV, sep=";")
    numericos = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    alfanumericos = df.select_dtypes(include=["object"]).columns.tolist()

    return {
        "registros": len(df),
        "campos_totales": len(df.columns),
        "campos_numericos": len(numericos),
        "campos_alfanumericos": len(alfanumericos),
        "nulos": int(df.isnull().sum().sum()),
        "duplicados": int(df.duplicated().sum()),
        "lista_numericos": numericos,
        "lista_alfanumericos": alfanumericos,
    }


def pagina_prediccion(modelo, scaler):
    st.title("🎓 SIPRE")
    st.subheader("Sistema Inteligente de Predicción de Riesgo Estudiantil")
    st.caption(
        "Configura el perfil de un estudiante y el modelo estimará su "
        "riesgo de bajo rendimiento académico."
    )

    st.markdown("### 📋 Perfil del estudiante")

    col1, col2 = st.columns(2)
    with col1:
        studytime = st.slider(
            "Tiempo de estudio semanal", min_value=1, max_value=4, value=2,
            help="1: menos de 2 horas | 2: 2 a 5 horas | 3: 5 a 10 horas | 4: más de 10 horas",
        )
        failures = st.slider("Materias reprobadas previamente (failures)", min_value=0, max_value=4, value=0)
        absences = st.slider("Ausencias acumuladas", min_value=0, max_value=93, value=4)
    with col2:
        g1 = st.slider("Nota primer parcial (G1)", min_value=0, max_value=20, value=12)
        g2 = st.slider("Nota segundo parcial (G2)", min_value=0, max_value=20, value=12)

    st.divider()

    if st.button("🔍 Predecir riesgo", type="primary", use_container_width=True):
        entrada = np.array([[studytime, failures, absences, g1, g2]])
        entrada_escalada = scaler.transform(entrada)

        probabilidad = float(modelo.predict(entrada_escalada, verbose=0).ravel()[0])
        en_riesgo = probabilidad >= 0.5

        st.markdown("### Resultado")
        if en_riesgo:
            st.error(
                f"🔴 Riesgo Detectado, probabilidad de riesgo alto: {probabilidad*100:.1f}%\n\n"
                "Se recomienda considerar una intervención pedagógica temprana."
            )
        else:
            st.success(
                f"🟢 Estudiante Estable, probabilidad de riesgo alto: {probabilidad*100:.1f}%\n\n"
                "El estudiante muestra indicadores dentro de un rango saludable."
            )

        st.progress(min(max(probabilidad, 0.0), 1.0))
        st.caption(f"Variables usadas: {', '.join(FEATURE_COLUMNS)}")

        st.markdown("### 📈 Cómo varía la predicción")
        variable_a_variar = st.selectbox(
            "Elige una variable para ver cómo cambia el riesgo si esa variable sube o baja, "
            "dejando las demás igual que arriba:",
            options=FEATURE_COLUMNS,
            index=4,
        )
        rangos = {
            "studytime": range(1, 5),
            "failures": range(0, 5),
            "absences": range(0, 40, 2),
            "G1": range(0, 21),
            "G2": range(0, 21),
        }
        valores_actuales = {"studytime": studytime, "failures": failures, "absences": absences, "G1": g1, "G2": g2}

        filas = []
        for valor in rangos[variable_a_variar]:
            fila = valores_actuales.copy()
            fila[variable_a_variar] = valor
            entrada_v = np.array([[fila["studytime"], fila["failures"], fila["absences"], fila["G1"], fila["G2"]]])
            prob_v = float(modelo.predict(scaler.transform(entrada_v), verbose=0).ravel()[0])
            filas.append({variable_a_variar: valor, "probabilidad_riesgo": prob_v})

        df_sensibilidad = pd.DataFrame(filas).set_index(variable_a_variar)
        st.line_chart(df_sensibilidad)
        st.caption(
            f"Cada punto es una predicción nueva del modelo, variando solo "
            f"{variable_a_variar} y dejando el resto de los valores fijos."
        )

    with st.expander("ℹ️ Acerca de este modelo"):
        st.write(
            "Red neuronal MLP (32, Dropout 0.3, 16, 1 con sigmoid) entrenada "
            "sobre el dataset Student Performance (UCI ML Repository) para "
            "clasificar el riesgo de bajo rendimiento académico (G3 menor a 10)."
        )


def pagina_dashboard():
    st.title("📊 Resumen de los datos")
    st.caption("Perfil del dataset original antes de reducirlo a las 5 variables del modelo.")

    perfil = perfil_del_dataset()

    col1, col2, col3 = st.columns(3)
    col1.metric("Registros", perfil["registros"])
    col2.metric("Campos totales", perfil["campos_totales"])
    col3.metric("Valores nulos", perfil["nulos"])

    col4, col5, col6 = st.columns(3)
    col4.metric("Campos numéricos", perfil["campos_numericos"])
    col5.metric("Campos alfanuméricos", perfil["campos_alfanumericos"])
    col6.metric("Duplicados encontrados", perfil["duplicados"])

    st.markdown("### Campos numéricos")
    st.write(", ".join(perfil["lista_numericos"]))

    st.markdown("### Campos alfanuméricos (texto o categorías)")
    st.write(", ".join(perfil["lista_alfanumericos"]))

    st.markdown("### Limpieza aplicada")
    st.write(
        "El pipeline revisa automáticamente duplicados y valores nulos sobre "
        "el dataset completo antes de seleccionar las 5 variables finales. "
        "En este dataset en particular no se encontraron duplicados ni "
        "valores nulos, porque ya venía curado por sus autores originales "
        "(Cortez y Silva, 2008)."
    )

    st.markdown("### Variables finales usadas por el modelo")
    st.write(", ".join(FEATURE_COLUMNS) + " (más la etiqueta riesgo, creada a partir de G3)")


def main():
    modelo, scaler = cargar_modelo_y_scaler()

    if modelo is None:
        st.error(
            "No se encontró el modelo entrenado en outputs/model.h5. "
            "Ejecuta primero python main.py para entrenar y guardar el "
            "modelo antes de usar esta app."
        )
        st.stop()

    tab1, tab2 = st.tabs(["🔍 Predicción", "📊 Resumen de datos"])

    with tab1:
        pagina_prediccion(modelo, scaler)

    with tab2:
        pagina_dashboard()


if __name__ == "__main__":
    main()
