"""
model/train.py

Entrena el MLP por 50 épocas y genera las gráficas de Accuracy y Loss
(train vs validación) para revisar si hay overfitting.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from model.build_model import construir_modelo
except ImportError:
    from build_model import construir_modelo

EPOCHS = 50
BATCH_SIZE = 16


def entrenar_modelo(
    X_train,
    y_train,
    X_test,
    y_test,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    verbose: int = 1,
):
    """Entrena el MLP de riesgo estudiantil y regresa el modelo y el historial."""
    modelo = construir_modelo(input_dim=X_train.shape[1])

    historial = modelo.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
    )

    return modelo, historial


def graficar_entrenamiento(historial, carpeta_salida: str) -> tuple[str, str]:
    """Genera y guarda las gráficas de Accuracy y Loss."""
    os.makedirs(carpeta_salida, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(historial.history["accuracy"], label="Entrenamiento (train)")
    plt.plot(historial.history["val_accuracy"], label="Validación (test)")
    plt.title("Accuracy por época, proyecto SIPRE")
    plt.xlabel("Época")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    ruta_accuracy = os.path.join(carpeta_salida, "accuracy.png")
    plt.tight_layout()
    plt.savefig(ruta_accuracy, dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(historial.history["loss"], label="Entrenamiento (train)")
    plt.plot(historial.history["val_loss"], label="Validación (test)")
    plt.title("Loss por época, proyecto SIPRE")
    plt.xlabel("Época")
    plt.ylabel("Loss (Binary Crossentropy)")
    plt.legend()
    plt.grid(alpha=0.3)
    ruta_loss = os.path.join(carpeta_salida, "loss.png")
    plt.tight_layout()
    plt.savefig(ruta_loss, dpi=150)
    plt.close()

    return ruta_accuracy, ruta_loss


def guardar_modelo(modelo, ruta_h5: str) -> None:
    """Guarda el modelo entrenado en formato .h5."""
    os.makedirs(os.path.dirname(ruta_h5), exist_ok=True)
    modelo.save(ruta_h5)


if __name__ == "__main__":
    import sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
    from pipeline.preprocess import preparar_pipeline_completo

    BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
    ruta_csv = os.path.join(BASE_DIR, "data", "student-mat.csv")

    datos = preparar_pipeline_completo(ruta_csv)
    modelo, historial = entrenar_modelo(
        datos["X_train"], datos["y_train"], datos["X_test"], datos["y_test"]
    )

    graficar_entrenamiento(historial, os.path.join(BASE_DIR, "outputs"))
    guardar_modelo(modelo, os.path.join(BASE_DIR, "outputs", "model.h5"))
    print("Entrenamiento finalizado. Modelo y gráficas guardados en outputs/.")
