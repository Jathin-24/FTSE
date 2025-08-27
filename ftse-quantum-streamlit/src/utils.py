import numpy as np
import joblib
import os

def load_classical_model(model_name, models_dir="models"):
    path = os.path.join(models_dir, f"{model_name}.joblib")
    return joblib.load(path)

def load_quantum_params(models_dir="models"):
    path = os.path.join(models_dir, "quantum_vqc_params.npz")
    return np.load(path, allow_pickle=True)