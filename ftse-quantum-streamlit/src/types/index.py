import streamlit as st
import joblib
import numpy as np
from src.classical_models import ClassicalModel
from src.quantum_model import QuantumModel
from src.utils import load_data, preprocess_data

# Load models
logistic_regression_model = joblib.load('models/logistic_regression.joblib')
random_forest_model = joblib.load('models/random_forest.joblib')
svm_model = joblib.load('models/svm.joblib')
neural_network_model = joblib.load('models/neural_network.joblib')
quantum_model_params = np.load('models/quantum_vqc_params.npz')

# Initialize Quantum Model (assuming a class exists in quantum_model.py)
quantum_model = QuantumModel(quantum_model_params)

# Streamlit UI
st.title("FTSE Quantum Project")

# Sidebar for user input
st.sidebar.header("User Input")

# Input fields for features (customize based on your model's requirements)
feature1 = st.sidebar.number_input("Feature 1", min_value=0.0, max_value=100.0, value=50.0)
feature2 = st.sidebar.number_input("Feature 2", min_value=0.0, max_value=100.0, value=50.0)
# Add more features as needed

# Button to make predictions
if st.sidebar.button("Predict"):
    # Prepare input data
    input_data = np.array([[feature1, feature2]])  # Adjust based on your model's input shape

    # Make predictions using classical models
    lr_prediction = logistic_regression_model.predict(input_data)
    rf_prediction = random_forest_model.predict(input_data)
    svm_prediction = svm_model.predict(input_data)
    nn_prediction = neural_network_model.predict(input_data)

    # Make predictions using the quantum model
    quantum_prediction = quantum_model.predict(input_data)

    # Display predictions
    st.subheader("Predictions")
    st.write(f"Logistic Regression Prediction: {lr_prediction[0]}")
    st.write(f"Random Forest Prediction: {rf_prediction[0]}")
    st.write(f"SVM Prediction: {svm_prediction[0]}")
    st.write(f"Neural Network Prediction: {nn_prediction[0]}")
    st.write(f"Quantum Model Prediction: {quantum_prediction[0]}")

# Optionally, add more features like data visualization, model evaluation, etc.