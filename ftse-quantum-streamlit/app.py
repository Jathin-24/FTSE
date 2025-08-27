import streamlit as st
import numpy as np
from src.classical_models import get_classical_models
from src.quantum_model import load_quantum_model

st.title("FTSE 100 Quantum & Classical Model Demo")

st.sidebar.header("Choose Model")
model_type = st.sidebar.selectbox("Model Type", ["Quantum VQC", "Random Forest", "SVM", "Neural Network", "Logistic Regression"])

# Example input features (replace with your real feature names and scaling)
feature_names = [
    "Returns", "High_Low_Pct", "Open_Close_Pct", "MA_Ratio_5", "MA_Ratio_20",
    "Volatility_10", "Volatility_20", "RSI", "MACD", "MACD_Histogram",
    "BB_Position", "BB_Width", "Volume_Ratio", "Returns_Lag1", "Returns_Lag2",
    "Returns_Lag3", "Momentum_5", "Momentum_10"
]

st.header("Input Features")
user_input = []
for feat in feature_names:
    val = st.number_input(f"{feat}", value=0.0, format="%.5f")
    user_input.append(val)
user_input = np.array(user_input).reshape(1, -1)

if st.button("Predict"):
    if model_type == "Quantum VQC":
        model = load_quantum_model()
        # For demo, use only as many features as n_qubits
        X = user_input[:, :model.n_qubits]
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]
        st.success(f"Quantum Prediction: {['Down', 'Sideways', 'Up'][pred]}")
        st.write("Probabilities:", {k: float(v) for k, v in zip(['Down', 'Sideways', 'Up'], proba)})
    else:
        models = get_classical_models()
        key = model_type.lower().replace(" ", "_")
        model = models.get(key)
        if model is not None:
            pred = model.predict(user_input)[0]
            proba = model.predict_proba(user_input)[0]
            st.success(f"Prediction: {['Down', 'Sideways', 'Up'][pred]}")
            st.write("Probabilities:", {k: float(v) for k, v in zip(['Down', 'Sideways', 'Up'], proba)})
        else:
            st.error("Model not found or failed to load.")