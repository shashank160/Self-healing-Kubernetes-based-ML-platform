# Training container for customer churn and iris models
# Used by K8s Jobs when the operator triggers retraining
FROM python:3.11-slim

# Set working directory inside the container
WORKDIR /app

# Install training dependencies
# Includes MLflow client for experiment tracking
RUN pip install --no-cache-dir \
    numpy==2.0.0 \
    pandas==2.2.3 \
    scikit-learn==1.5.0 \
    onnx==1.17.0 \
    onnxruntime==1.19.2 \
    skl2onnx==1.16.0 \
    joblib==1.4.2 \
    mlflow==2.16.0

# Copy the training script
COPY train.py .

# Default command (will be overridden by K8s Job args)
# Example: python train.py churn retrain 2.0.0
ENTRYPOINT ["python3", "train.py"]
