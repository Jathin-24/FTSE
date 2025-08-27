import numpy as np
from .utils import load_quantum_params

class DummyQuantumVQC:
    """A placeholder for the real PennyLaneVQC. Only for demonstration."""
    def __init__(self, params, n_qubits, n_layers, n_classes):
        self.params = params
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_classes = n_classes

    def predict(self, X):
        # Dummy prediction: random class
        return np.random.choice(self.n_classes, size=(len(X),))

    def predict_proba(self, X):
        # Dummy probabilities
        probs = np.random.dirichlet(np.ones(self.n_classes), size=len(X))
        return probs

def load_quantum_model():
    data = load_quantum_params()
    params = data["params"]
    n_qubits = int(data["n_qubits"])
    n_layers = int(data["n_layers"])
    n_classes = int(data["n_classes"])
    return DummyQuantumVQC(params, n_qubits, n_layers, n_classes)