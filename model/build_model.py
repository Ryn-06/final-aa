"""
model/build_model.py

Construye la red neuronal MLP utilizando Scikit-Learn.
"""

from sklearn.neural_network import MLPClassifier


def construir_modelo(input_dim: int = 5):
    """Crea una red neuronal Perceptrón Multicapa (MLP) para clasificación binaria."""
    modelo = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        max_iter=200,
        random_state=42,
    )
    return modelo