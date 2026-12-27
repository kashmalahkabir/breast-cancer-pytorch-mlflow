# Import the Breast Cancer dataset from Scikit-Learn
from sklearn.datasets import load_breast_cancer
# Load the dataset
data = load_breast_cancer()
# Separate input features (X) and target/output labels (y)
X = data.data
y = data.target
# Display the number of rows and columns in the dataset
print("Rows and columns:", X.shape)
print("First 5 feature names:", data.feature_names[:5])
print("Target names:", data.target_names)
# Count malignant and benign cases
print("Malignant (0):", (y == 0).sum(), " Benign (1):", (y == 1).sum())
# Import functions for splitting and scaling data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
# Split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
# Standardize features to bring them to a similar scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# Convert data into PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)

print("Train:", X_train.shape, "Test:", X_test.shape)

import torch.nn as nn
import mlflow
# Set MLflow tracking database and experiment name
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("breast-cancer-pytorch")

# Function to train and evaluate the model
# lr = learning rate, hidden = hidden layer neurons
def train_model(lr, hidden):
     # Set random seed for reproducible results
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(30, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 1),
        nn.Sigmoid(),
    )
    loss_fn = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(100):
        pred = model(X_train)
        loss = loss_fn(pred, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    
    with torch.no_grad():
        test_pred = (model(X_test) > 0.5).float()
        accuracy = (test_pred == y_test).float().mean().item()
    return model, loss.item(), accuracy

# Test model with different learning rates
for lr in [0.001, 0.01, 0.1]:
    with mlflow.start_run(run_name=f"lr_{lr}"):
        # Train model with selected learning rate
        model, final_loss, accuracy = train_model(lr, 16)
        mlflow.log_param("learning_rate", lr)
        mlflow.log_param("hidden_units", 16)
        mlflow.log_param("epochs", 100)
        mlflow.log_metric("train_loss", final_loss)
        mlflow.log_metric("test_accuracy", accuracy)
        print("lr", lr, "loss", round(final_loss, 4), "accuracy", round(accuracy, 4))

with mlflow.start_run(run_name="final_model"):
     # Train final model with learning rate 0.01
    model, final_loss, accuracy = train_model(0.01, 16)
    mlflow.log_param("learning_rate", 0.01)
    mlflow.log_param("hidden_units", 16)
    mlflow.log_param("epochs", 100)
    mlflow.log_metric("train_loss", final_loss)
    mlflow.log_metric("test_accuracy", accuracy)
    mlflow.pytorch.log_model(model, name="model", input_example=X_train[:5].numpy())
    print("Final model logged. Accuracy:", round(accuracy, 4))
 import numpy as np
# Save scaler mean and scale values
np.savez("scaler.npz", mean=scaler.mean_, scale=scaler.scale_)
# Save trained model weights and biases
torch.save(model.state_dict(), "model.pt")
