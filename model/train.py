"""
model/train.py

Entrena la red neuronal MLP de riesgo estudiantil, genera la gráfica de pérdida (loss)
y guarda el modelo junto con el escalador.
"""

from __future__ import annotations

import os
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from model.build_model import construir_modelo
except ImportError:
    from build_model import construir_modelo


def entrenar_modelo(X_train, y_train):
    """Entrena la red neuronal MLP."""
    modelo = construir_modelo(input_dim=X_train.shape[1])
    modelo.fit(X_train, y_train)
    return modelo


def graficar_entrenamiento(modelo, carpeta_salida: str) -> str:
    """Genera y guarda la curva de pérdida (loss)."""
    os.makedirs(carpeta_salida, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(modelo.loss_curve_, label="Pérdida (Loss)")
    plt.title("Curva de Pérdida (Loss) - Proyecto SIPRE")
    plt.xlabel("Iteración")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    
    ruta_loss = os.path.join(carpeta_salida, "loss.png")
    plt.tight_layout()
    plt.savefig(ruta_loss, dpi=150)
    plt.close()

    return ruta_loss


def guardar_modelo(modelo, ruta_pkl: str) -> None:
    """Guarda el modelo entrenado en formato .pkl."""
    os.makedirs(os.path.dirname(ruta_pkl), exist_ok=True)
    joblib.dump(modelo, ruta_pkl)


if __name__ == "__main__":
    import sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
    from pipeline.preprocess import preparar_pipeline_completo

    BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
    ruta_csv = os.path.join(BASE_DIR, "data", "student-mat.csv")

    datos = preparar_pipeline_completo(ruta_csv)
    modelo = entrenar_modelo(datos["X_train"], datos["y_train"])

    outputs_dir = os.path.join(BASE_DIR, "outputs")
    graficar_entrenamiento(modelo, outputs_dir)
    guardar_modelo(modelo, os.path.join(outputs_dir, "model.pkl"))

    print("✅ Entrenamiento exitoso. Modelo guardado en outputs/model.pkl, scaler.pkl y gráficas creadas.")