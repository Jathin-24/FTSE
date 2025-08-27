from .utils import load_classical_model

MODEL_NAMES = [
    "random_forest",
    "svm",
    "neural_network",
    "logistic_regression"
]

def get_classical_models():
    models = {}
    for name in MODEL_NAMES:
        try:
            models[name] = load_classical_model(name)
        except Exception as e:
            models[name] = None
    return models