"""
model/build_model.py

Define el MLP para clasificación binaria (riesgo académico).

Arquitectura:
    Entrada  -> 5 features (studytime, failures, absences, G1, G2)
    Capa 1   -> Dense(32, activation="relu")
    Dropout  -> 0.3
    Capa 2   -> Dense(16, activation="relu")
    Salida   -> Dense(1, activation="sigmoid")
"""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers


def construir_modelo(input_dim: int = 5, learning_rate: float = 0.001) -> keras.Model:
    """Construye y compila el MLP de clasificación binaria de riesgo estudiantil."""
    modelo = keras.Sequential(
        [
            layers.Input(shape=(input_dim,), name="entrada_features"),
            layers.Dense(32, activation="relu", name="capa_oculta_1"),
            layers.Dropout(0.3, name="dropout_regularizacion"),
            layers.Dense(16, activation="relu", name="capa_oculta_2"),
            layers.Dense(1, activation="sigmoid", name="salida_probabilidad_riesgo"),
        ],
        name="SIPRE_MLP",
    )

    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return modelo


if __name__ == "__main__":
    m = construir_modelo()
    m.summary()
