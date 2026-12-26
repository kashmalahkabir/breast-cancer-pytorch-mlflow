# Breast Cancer Classification (PyTorch + MLflow)

Predicts whether a tumour is malignant or benign from 30 measurements, using a small PyTorch neural network. All experiments are tracked with MLflow.

- Data: scikit-learn built-in breast cancer dataset (569 patients, 30 features)
- Split: 80% train, 20% test, features scaled with StandardScaler
- Model: 30 inputs, 16 hidden units (ReLU), 1 output (Sigmoid), trained 100 epochs with Adam and BCE loss
- MLflow: 3 runs with learning rates 0.001, 0.01, 0.1 (parameters and metrics logged), plus a final model run
- Best setting: learning rate 0.01, test accuracy 0.9825

## Run
pip install -r requirements-train.txt
python train.py
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
Then open http://127.0.0.1:5000