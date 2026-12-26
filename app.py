import numpy as np
import streamlit as st
import torch
import torch.nn as nn

model = nn.Sequential(nn.Linear(30, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())
model.load_state_dict(torch.load("model.pt"))
model.eval()
s = np.load("scaler.npz")

example = "17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189"

st.title("Breast Cancer Classifier (PyTorch)")
text = st.text_area("30 measurements, separated by commas", example)

if st.button("Predict"):
    values = [float(v) for v in text.split(",")]
    if len(values) != 30:
        st.error("Please enter exactly 30 numbers.")
    else:
        x = (np.array(values) - s["mean"]) / s["scale"]
        x = torch.tensor(x, dtype=torch.float32).reshape(1, 30)
        with torch.no_grad():
            prob = model(x).item()
        label = "benign" if prob > 0.5 else "malignant"
        st.write(f"Prediction: {label} (benign probability {prob:.4f})")