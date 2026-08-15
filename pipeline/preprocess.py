"""
pipeline/preprocess.py

Carga el dataset student-mat.csv, crea la variable objetivo "riesgo" y
deja los datos normalizados y listos para la red neuronal.

Reglas:
- El archivo usa ";" como separador.
- riesgo = 1 si G3 < 10, riesgo = 0 si G3 >= 10.
- Variables de entrada: studytime, failures, absences, G1, G2.
- G3 se elimina de las variables de entrada una vez creado "riesgo".
- Normalización con StandardScaler.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = ["studytime", "failures", "absences", "G1", "G2"]
TARGET_COLUMN = "riesgo"


def cargar_datos(ruta_csv: str) -> pd.DataFrame:
    """Carga el dataset crudo desde un CSV separado por punto y coma."""
    if not os.path.exists(ruta_csv):
        raise FileNotFoundError(f"No se encontró el archivo de datos en: {ruta_csv}")

    df = pd.read_csv(ruta_csv, sep=";")
    return df


def crear_variable_riesgo(df: pd.DataFrame) -> pd.DataFrame:
    """Crea la columna binaria riesgo a partir de la nota final G3."""
    df = df.copy()
    df[TARGET_COLUMN] = np.where(df["G3"] < 10, 1, 0)
    return df


def seleccionar_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Selecciona las columnas relevantes para el modelo y descarta G3."""
    columnas_finales = FEATURE_COLUMNS + [TARGET_COLUMN]
    return df[columnas_finales].copy()


def limpiar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza sobre el dataset completo: elimina duplicados y nulos.

    Se hace antes de reducir a las 5 columnas de entrada, para no borrar
    estudiantes reales que coincidan por casualidad en esos 5 valores.
    """
    df = df.drop_duplicates()
    df = df.dropna()
    return df.reset_index(drop=True)


def dividir_y_normalizar(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Separa en train/test y aplica StandardScaler ajustado solo con train."""
    X = df[FEATURE_COLUMNS].values
    y = df[TARGET_COLUMN].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def preparar_pipeline_completo(ruta_csv: str, test_size: float = 0.2, random_state: int = 42):
    """Orquesta el preprocesamiento completo y regresa todo lo necesario
    para entrenar y evaluar el modelo."""
    df_crudo = cargar_datos(ruta_csv)
    df_limpio_completo = limpiar_datos(df_crudo)
    df_con_riesgo = crear_variable_riesgo(df_limpio_completo)
    df_limpio = seleccionar_variables(df_con_riesgo)

    X_train, X_test, y_train, y_test, scaler = dividir_y_normalizar(
        df_limpio, test_size=test_size, random_state=random_state
    )

    return {
        "df_crudo": df_crudo,
        "df_limpio": df_limpio,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_columns": FEATURE_COLUMNS,
    }


if __name__ == "__main__":
    ruta = os.path.join(os.path.dirname(__file__), "..", "data", "student-mat.csv")
    resultado = preparar_pipeline_completo(ruta)
    print("Filas después de limpieza:", len(resultado["df_limpio"]))
    print("Distribución de riesgo:")
    print(resultado["df_limpio"][TARGET_COLUMN].value_counts())
    print("X_train shape:", resultado["X_train"].shape)
    print("X_test shape:", resultado["X_test"].shape)
