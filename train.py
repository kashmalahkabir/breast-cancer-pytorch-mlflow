
import torch.nn as nn
import mlflow
import optuna
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Split data into training and testing
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Further split training data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full,
    test_size=0.2, random_state=42, stratify=y_train_full
)

# Scale data without validation/test leakage
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# Convert into PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
y_val = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)

# MLflow setup
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("breast-cancer-pytorch")

# Training function
def train_model(lr, hidden):
    torch.manual_seed(42)

    model = nn.Sequential(
        nn.Linear(30, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 1),
        nn.Sigmoid()
    )

    loss_fn = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(100):
        model.train()
        pred = model(X_train)
        loss = loss_fn(pred, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model, loss.item()


# Optuna objective function
def objective(trial):

    # Optuna automatically selects hyperparameters
    lr = trial.suggest_float("learning_rate", 0.0001, 0.1, log=True)
    hidden = trial.suggest_int("hidden_units", 8, 64, step=8)

    model, loss = train_model(lr, hidden)

    # Evaluate on validation data
    model.eval()

    with torch.no_grad():
        predictions = (model(X_val) > 0.5).float()
        accuracy = (predictions == y_val).float().mean().item()

    return accuracy


# Create Optuna study
study = optuna.create_study(direction="maximize")

# Run 20 trials
study.optimize(objective, n_trials=20)

# Display best results
print("Best Parameters:", study.best_params)
print("Best Validation Accuracy:", study.best_value)


# Train final model using best parameters
best_lr = study.best_params["learning_rate"]
best_hidden = study.best_params["hidden_units"]

# Refit scaler on complete 80% training data
final_scaler = StandardScaler()
X_train_final = final_scaler.fit_transform(X_train_full)
X_test_final = final_scaler.transform(X_test)

X_train_final = torch.tensor(X_train_final, dtype=torch.float32)
X_test_final = torch.tensor(X_test_final, dtype=torch.float32)

y_train_final = torch.tensor(
    y_train_full, dtype=torch.float32
).reshape(-1, 1)

y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)

# Final training
torch.manual_seed(42)

model = nn.Sequential(
    nn.Linear(30, best_hidden),
    nn.ReLU(),
    nn.Linear(best_hidden, 1),
    nn.Sigmoid()
)

loss_fn = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=best_lr)

for epoch in range(100):
    model.train()

    pred = model(X_train_final)
    loss = loss_fn(pred, y_train_final)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Final testing
model.eval()

with torch.no_grad():
    test_pred = (model(X_test_final) > 0.5).float()
    accuracy = (test_pred == y_test).float().mean().item()

print("Final Test Accuracy:", accuracy)

# MLflow tracking
with mlflow.start_run(run_name="optuna_final_model"):

    mlflow.log_param("learning_rate", best_lr)
    mlflow.log_param("hidden_units", best_hidden)
    mlflow.log_param("epochs", 100)
    mlflow.log_param("optuna_trials", 20)

    mlflow.log_metric("train_loss", loss.item())
    mlflow.log_metric("test_accuracy", accuracy)

    mlflow.pytorch.log_model(
        model,
        name="model",
        input_example=X_train_final[:5].numpy()
    )

# Save scaler and model
np.savez(
    "scaler.npz",
    mean=final_scaler.mean_,
    scale=final_scaler.scale_
)

torch.save(model.state_dict(), "model.pt")

print("Model and scaler saved successfully!")
