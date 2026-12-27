# Breast Cancer Classification – Viva Notes
## PyTorch + MLflow + Streamlit

### Project Overview
This project predicts whether a breast tumour is benign or malignant using a PyTorch neural network.

### Important Project Details
- Dataset: Scikit-learn Breast Cancer dataset.
- Samples: 569.
- Input features: 30.
- Data split: 80% training, 20% testing.
- Preprocessing: StandardScaler.
- Neural network: 30 input neurons, 16 hidden neurons, 1 output neuron.
- Activation functions: ReLU and Sigmoid.
- Loss function: Binary Cross-Entropy (BCELoss).
- Optimizer: Adam.
- Training: 100 epochs.
- MLflow: Tracks experiments with learning rates 0.001, 0.01 and 0.1.
- Best reported accuracy: 98.25% with learning rate 0.01.
- model.pt: Stores trained model parameters.
- scaler.npz: Stores scaling values.
- app.py: Provides predictions through Streamlit.

### Project Workflow
1. Load the dataset.
2. Split and standardize the data.
3. Convert data into PyTorch tensors.
4. Train the neural network.
5. Track experiments using MLflow.
6. Save the model and scaler.
7. Use Streamlit for predictions.

### 10 Important Viva Questions and Answers

**Q1. What is the purpose of this project?**

To classify breast tumours as benign or malignant using machine learning.

**Q2. What is PyTorch?**

PyTorch is a framework used to build and train neural networks.

**Q3. What is MLflow?**

MLflow tracks machine learning experiments, parameters, metrics and models.

**Q4. What is Streamlit?**

Streamlit is a Python framework used to create interactive web applications.

**Q5. Why do we use StandardScaler?**

It standardizes features so they have comparable scales.

**Q6. What is the architecture of our neural network?**

It has 30 input neurons, 16 hidden neurons and 1 output neuron.

**Q7. What are ReLU and Sigmoid?**

ReLU is used in the hidden layer. Sigmoid produces an output probability between 0 and 1.

**Q8. What are BCELoss and Adam?**

BCELoss measures prediction error, while Adam updates model parameters to reduce that error.

**Q9. Why do we test different learning rates?**

To compare model performance and find a suitable learning rate.

**Q10. How does the application make predictions?**

Streamlit accepts 30 measurements, scales them, passes them to the trained model and displays Benign or Malignant.

### Commands to Run the Project

Install dependencies:
pip install -r requirements-train.txt

Train model:
python train.py

Start MLflow:
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db

Run application:
streamlit run app.py

### Conclusion
The project uses Scikit-learn for data preprocessing, PyTorch for classification, MLflow for experiment tracking and Streamlit for the user interface.
