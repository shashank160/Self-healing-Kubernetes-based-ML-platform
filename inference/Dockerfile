# Multi-model inference server for customer churn and iris classification
# Uses ONNX Runtime for fast inference, FastAPI for the API layer
FROM python:3.11-slim

# Set working directory inside the container
WORKDIR /app

# Install Python dependencies with pinned versions
# These are small enough to keep the image lightweight (~400 MB)
RUN pip install --no-cache-dir \
    fastapi==0.115.0 \
    'uvicorn[standard]==0.30.6' \
    onnxruntime==1.19.2 \
    numpy==2.0.0 \
    pandas==2.2.3 \
    pydantic==2.9.2 \
    prometheus-client==0.21.0 \
    pg8000==1.31.2

# Copy the inference server code
COPY server.py .

# Create directory where ONNX models will be mounted
# In K8s, this gets a ConfigMap volume mount with churn.onnx + iris.onnx
RUN mkdir -p /models

# Expose port 8080 for the FastAPI server
EXPOSE 8080

# Start the server with uvicorn (1 worker is enough for our load)
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
