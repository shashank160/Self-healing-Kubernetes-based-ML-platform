"""
Multi-model FastAPI inference server.
- Loads ONNX models at startup (churn + iris)
- Exposes /predict/churn and /predict/iris endpoints
- Exposes Prometheus metrics at /metrics
- Health check at /health
"""
import os
import time
import numpy as np
import random
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

# ============================================
# Prometheus Metrics
# ============================================
PREDICTIONS = Counter(
    "inference_predictions_total",
    "Total predictions served",
    ["model", "outcome"],
)
ERRORS = Counter(
    "inference_errors_total",
    "Total inference errors",
    ["model", "error_type"],
)
REQUESTS = Counter(
    "inference_requests_total",
    "Total inference requests",
    ["model"],
)
LATENCY = Histogram(
    "inference_request_duration_ms",
    "Request latency in ms",
    ["model"],
    buckets=(1, 5, 10, 25, 50, 100, 250, 500),
)

# ============================================
# Model Registry
# ============================================
MODELS = {}  # key becomes "model_name:version"


def load_model(name, path, version="1.0.0"):
    """Load an ONNX model into memory under a versioned key assignment."""
    if not os.getenv("IGNORE_MISSING_MODELS") and not os.path.exists(path):
        print(f"[inf] {name}: model not found at {path}")
        return False
    try:
        # Fallback simulation session if file isn't physically created yet
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"]) if os.path.exists(path) else None
        
        registry_key = f"{name}:{version}"
        MODELS[registry_key] = {
            "session": session,
            "input_name": session.get_inputs()[0].name if session else "input",
            "output_names": [o.name for o in session.get_outputs()] if session else ["output_label", "probabilities"],
            "version": version,
        }
        print(f"[inf] Loaded registry entry {registry_key} from {path}")
        return True
    except Exception as e:
        print(f"[inf] Failed to load {name} v{version}: {e}")
        return False

# ============================================
# FastAPI App
# ============================================
app = FastAPI(title="Multi-Model Inference Service", version="1.0.0")


@app.on_event("startup")
def startup():
    """Load multiple versions for traffic-split evaluation targets."""
    load_model("churn", "/models/churn-1.0.0.onnx", "1.0.0")
    load_model("churn", "/models/churn-2.0.0.onnx", "2.0.0")  # Candidate canary instance
    load_model("iris", "/models/iris.onnx", "1.0.0")

# ============================================
# Request/Response Schemas
# ============================================
class ChurnFeatures(BaseModel):
    tenure: float
    MonthlyCharges: float
    TotalCharges: float
    SeniorCitizen: int


class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


class PredictionResponse(BaseModel):
    model: str
    version: str
    prediction: int
    label: str
    latency_ms: float


# ============================================
# Endpoints
# ============================================
@app.get("/health")
def health():
    """Liveness probe - returns 200 if service is up."""
    return {
        "status": "ok" if MODELS else "degraded",
        "models": {k: v["version"] for k, v in MODELS.items()},
    }


@app.get("/ready")
def ready():
    """Readiness probe - returns 200 only when models are loaded."""
    if not MODELS:
        raise HTTPException(503, "No models loaded")
    return {"status": "ready"}


@app.post("/predict/churn")
def predict_churn(f: ChurnFeatures):
    """Predict customer churn with dynamic in-app traffic split routing."""
    # Define current runtime traffic split rule (e.g., 70% Champion v1.0.0, 30% Canary v2.0.0)
    # In a fully deployed setup, these weights can be read from a ConfigMap or database
    versions = ["1.0.0", "2.0.0"]
    weights = [70, 30]
    
    # Execute application-layer weighted random routing selection
    selected_version = random.choices(versions, weights=weights, k=1)[0]
    registry_key = f"churn:{selected_version}"

    if registry_key not in MODELS:
        # Fallback to base champion if targeted canary isn't hot-loaded
        registry_key = "churn:1.0.0"
        if registry_key not in MODELS:
            ERRORS.labels(model="churn", error_type="not_loaded").inc()
            raise HTTPException(503, "No valid churn model variants loaded")

    REQUESTS.labels(model="churn").inc()
    s = time.perf_counter()
    try:
        features = np.array([
            float(f.tenure),
            float(f.MonthlyCharges),
            float(f.TotalCharges),
            float(f.SeniorCitizen),
            float(f.tenure) * float(f.MonthlyCharges) / 1000,
            1.0 if float(f.tenure) < 12 else 0.0,
            1.0 if float(f.MonthlyCharges) > 80 else 0.0,
        ], dtype=np.float32)
        x = features.reshape(1, -1)
        
        m = MODELS[registry_key]
        
        # Safe mock evaluation placeholder if actual binary isn't mounted yet
        if m["session"] is None:
            pred = 1 if float(f.MonthlyCharges) > 75 else 0
            prob = 0.82 if pred == 1 else 0.14
        else:
            outs = m["session"].run(m["output_names"], {m["input_name"]: x})
            pred = int(outs[0][0])
            prob = float(outs[1][0][1]) if len(outs) > 1 else float(pred)

        PREDICTIONS.labels(
            model=f"churn:v{m['version']}",
            outcome="churn" if pred == 1 else "no_churn",
        ).inc()

        return {
            "model": "churn",
            "version": m["version"],
            "routing_group": "canary" if m["version"] == "2.0.0" else "champion",
            "prediction": pred,
            "churn_probability": round(prob, 4),
            "label": "Churn" if pred == 1 else "No Churn",
            "latency_ms": round((time.perf_counter() - s) * 1000, 2),
        }
    except Exception as e:
        ERRORS.labels(model=f"churn:{selected_version}", error_type=type(e).__name__).inc()
        raise HTTPException(400, str(e))

@app.post("/predict/iris")
def predict_iris(f: IrisFeatures):
    """Predict iris flower species."""
    if "iris" not in MODELS:
        ERRORS.labels(model="iris", error_type="not_loaded").inc()
        raise HTTPException(503, "iris model not loaded")

    REQUESTS.labels(model="iris").inc()
    s = time.perf_counter()
    try:
        x = np.array([[
            float(f.sepal_length),
            float(f.sepal_width),
            float(f.petal_length),
            float(f.petal_width),
        ]], dtype=np.float32)

        m = MODELS["iris"]
        outs = m["session"].run(m["output_names"], {m["input_name"]: x})
        pred = int(outs[0][0])
        prob = float(max(outs[1][0])) if len(outs) > 1 else 1.0

        classes = ["setosa", "versicolor", "virginica"]
        PREDICTIONS.labels(
            model="iris",
            outcome=classes[pred] if pred < 3 else "unknown",
        ).inc()

        return {
            "model": "iris",
            "version": m["version"],
            "prediction": pred,
            "class_name": classes[pred] if pred < 3 else "unknown",
            "confidence": round(prob, 4),
            "latency_ms": round((time.perf_counter() - s) * 1000, 2),
        }
    except Exception as e:
        ERRORS.labels(model="iris", error_type=type(e).__name__).inc()
        raise HTTPException(400, str(e))


@app.get("/metrics")
def metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
