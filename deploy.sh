#!/bin/bash
# ============================================
# Self-Healing MLOps Platform - One-Shot Deploy Script
# ============================================
# Optimized for shared hostPath storage alignment
# ============================================

set -e  # Exit on any error

echo "=========================================="
echo "🚀 Self-Healing MLOps Platform Deploy"
echo "=========================================="

cd ~/mlops-platform

# ============================================
# Step 1: Install kind if needed
# ============================================
echo ""
echo "=== Step 1: Installing kind (K8s in Docker) ==="
if ! command -v kind &> /dev/null; then
    curl -Lo ./kind https://kind.sigs.k8s.io/dl/v0.24.0/kind-linux-amd64
    chmod +x ./kind
    sudo mv ./kind /usr/local/bin/kind
    echo "✅ kind installed"
else
    echo "✅ kind already installed"
fi
kind version

# ============================================
# Step 2: Create kind cluster
# ============================================
echo ""
echo "=== Step 2: Creating kind cluster ==="
if ! kind get clusters 2>/dev/null | grep -q mlops; then
    kind create cluster --name mlops --wait 120s
    echo "✅ Cluster created"
else
    echo "✅ Cluster already exists"
fi
kubectl get nodes

# ============================================
# Step 3: Install Python dependencies
# ============================================
echo ""
echo "=== Step 3: Installing Python dependencies ==="
pip install --user --quiet \
    numpy pandas scikit-learn onnx onnxruntime skl2onnx joblib \
    scipy fastapi 'uvicorn[standard]' pydantic prometheus-client \
    kopf kubernetes requests mlflow python-multipart 2>&1 | tail -3
echo "✅ Dependencies installed"

# ============================================
# Step 4: Train initial models
# ============================================
echo ""
echo "=== Step 4: Training initial models (churn + iris) ==="
echo "Training churn v1.0.0..."
python3 Training/train.py churn train 1.0.0
echo ""
echo "Training iris v1.0.0..."
python3 Training/train.py iris train 1.0.0
echo ""
echo "✅ Models trained"
ls -la artifacts/

# ============================================
# Step 5: Provision Shared Volume Path
# ============================================
echo ""
echo "=== Step 5: Provisioning Shared Volume Path ==="
# Ensure root directory and mlflow subdirectory exist on local file mount path
sudo mkdir -p /tmp/mlops-shared-data/mlflow
sudo chmod -R 777 /tmp/mlops-shared-data

# Copy binaries and artifacts natively into the pipeline's path
cp artifacts/churn-1.0.0.onnx /tmp/mlops-shared-data/
cp artifacts/iris-1.0.0.onnx /tmp/mlops-shared-data/
cp artifacts/churn-baseline.pkl /tmp/mlops-shared-data/
cp artifacts/iris-baseline.pkl /tmp/mlops-shared-data/
# ============================================
# Step 6: Build Docker images
# ============================================
echo ""
echo "=== Step 6: Building Docker images ==="
echo "Building MLflow tracker image..."
docker build -f inference/Dockerfile.mlflow -t mlflow:v1 .
echo "Building inference image..."
docker build -t churn-inference:v1 inference/
echo "Building training image..."
docker build -f Training/Dockerfile -t churn-trainer:v1 Training/
echo "Building platform operator image..."
docker build -f plat_operator/Dockerfile -t mlops-api:v1 .   
echo "✅ All images built"

# ============================================
# Step 7: Load images into kind
# ============================================
echo ""
echo "=== Step 7: Loading images into kind ==="
kind load docker-image mlflow:v1 --name mlops
kind load docker-image churn-inference:v1 --name mlops
kind load docker-image churn-trainer:v1 --name mlops
kind load docker-image mlops-api:v1 --name mlops   
echo "✅ Images loaded"

# ============================================
# Step 8: Apply K8s manifests (CRD Folder Aligned)
# ============================================
echo ""
echo "=== Step 8: Applying K8s Custom Resource Definitions & Manifests ==="

# ✅ PERMANENT FIX: Loops through and applies every individual CRD file in your manifests/ folder
if [ -d manifests ]; then
    echo "📦 Registering Custom Resource Definitions from manifests/..."
    kubectl apply -f manifests/crd_drift_detector.yaml
    kubectl apply -f manifests/crd_model_deployment.yaml
    # Add any other specific CRD files here if needed, or simply apply the directory:
    # kubectl apply -f manifests/
fi

# Apply the main infrastructure setup
kubectl apply -f k8s/manifests.yaml
echo "✅ All CRDs and core infrastructure manifests applied successfully!"
# ============================================
# Step 9: Wait for pods to be ready
# ============================================
echo ""
echo "=== Step 9: Waiting for pods ==="

echo "Waiting for MLflow..."
kubectl -n mlops wait --for=condition=ready pod -l app=mlflow --timeout=180s

echo "Waiting for inference..."
kubectl -n mlops wait --for=condition=ready pod -l app=churn-inference --timeout=120s

echo "Waiting for API/operator..."
kubectl -n mlops wait --for=condition=ready pod -l app=mlops-api --timeout=120s

echo "✅ All pods ready and synchronized!"

# ============================================
# Step 10: Show deployment status
# ============================================
echo ""
echo "=========================================="
echo "✅ DEPLOYMENT COMPLETE"
echo "=========================================="
echo ""
echo "📊 Pods running:"
kubectl -n mlops get pods
echo ""
echo "🔧 CRDs installed:"
kubectl get crds | grep mlops.io || echo "❌ No CRDs detected under mlops.io"
echo ""
echo "📦 Services:"
kubectl -n mlops get services
echo ""
echo "=========================================="
echo "🎉 Platform is ready!"
echo "=========================================="
echo ""
echo "To access the dashboard, run this in a NEW terminal:"
echo "   kubectl -n mlops port-forward svc/mlops-api 8000:8000"
echo "   Then open http://localhost:8000 in your browser"
echo ""
echo "To access MLflow UI, run this in another terminal:"
echo "   kubectl -n mlops port-forward svc/mlflow 5000:5000"
echo "   Then open http://localhost:5000 in your browser"
echo ""
echo "To view the operator logs:"
echo "   kubectl -n mlops logs -l app=mlops-api -c api --tail=50"
echo ""
echo "To create a sample DriftDetector:"
echo "   kubectl -n mlops apply -f - <<EOF"
echo "   apiVersion: mlops.io/v1"
echo "   kind: DriftDetector"
echo "   metadata:"
echo "     name: churn-drift"
echo "   spec:"
echo "     modelName: churn"
echo "     schedule: \"*/5 * * * *\""
echo "     autoRetrain: true"
echo "   EOF"
echo ""
echo "To inject drift:"
API_POD=\$(kubectl -n mlops get pod -l app=mlops-api -o jsonpath='{.items[0].metadata.name}')
echo "   kubectl -n mlops exec -it \$API_POD -- python -c \"import requests; requests.post('http://localhost:8000/api/dataset/inject-drift?model=churn&severity=high')\""