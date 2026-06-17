"""
Multi-model FastAPI inference server with PostgreSQL live data logging.
- Loads ONNX models at startup (churn + iris)
- Logs live serving-time features to PostgreSQL for drift auditing
- Exposes Prometheus metrics at /metrics
- Health check at /health
"""
import os
import time
import json
import random
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel
import pg8000.dbapi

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
# Model Registry & Database Config
# ============================================
MODELS = {}  # key becomes "model_name:version"

DB_HOST = os.getenv("DB_HOST", "postgres")
DB_USER = os.getenv("DB_USER", "mlops_user")
DB_PASS = os.getenv("DB_PASS", "mlops_password")
DB_NAME = os.getenv("DB_NAME", "mlops_metadata")

def init_db():
    """Ensure our relational event log table exists in Postgres."""
    try:
        conn = pg8000.dbapi.connect(host=DB_HOST, user=DB_USER, password=DB_PASS, database=DB_NAME, port=5432)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions_log (
                id SERIAL PRIMARY KEY,
                timestamp DOUBLE PRECISION,
                model_name TEXT,
                version TEXT,
                features TEXT,
                prediction INTEGER,
                probability REAL
            )
        """)
        conn.commit()
        conn.close()
        print("[db] PostgreSQL production event store successfully initialized!")
    except Exception as e:
        print(f"[db] PostgreSQL connection warning: {e}. Falling back to clean execution.")

def log_prediction_to_db(model_name: str, version: str, features_dict: dict, prediction: int, prob: float):
    """Persist structured real-time serving features straight into the central SQL repository using pg8000 positional paramstyle."""
    try:
        conn = pg8000.dbapi.connect(host=DB_HOST, user=DB_USER, password=DB_PASS, database=DB_NAME, port=5432)
        cursor = conn.cursor()
        # ✅ FIXED: Swapped out %s for pg8000 param markers (:1, :2, etc.)
        cursor.execute(
            "INSERT INTO predictions_log (timestamp, model_name, version, features, prediction, probability) VALUES (:1, :2, :3, :4, :5, :6)",
            [time.time(), model_name, version, json.dumps(features_dict), prediction, prob]
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[db] Non-blocking database transaction log write failure: {e}")

def load_model(name, path, version="1.0.0"):
    """Load ONNX runtime sessions defensively or fall back to baseline heuristics."""
    try:
        if os.path.exists(path):
            session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            input_name = session.get_inputs()[0].name
            output_names = [o.name for o in session.get_outputs()]
            expected_shape = session.get_inputs()[0].shape
        else:
            print(f"[inf] {name} v{version}: no ONNX file at {path}, using heuristic fallback")
            session = None
            input_name = "input"
            output_names = ["output_label", "probabilities"]
            expected_shape = None

        registry_key = f"{name}:{version}"
        MODELS[registry_key] = {
            "session": session,
            "input_name": input_name,
            "output_names": output_names,
            "version": version,
            "heuristic": session is None,
            "expected_shape": expected_shape,
        }
        print(f"[inf] Loaded registry entry {registry_key} from {path} (heuristic={session is None})")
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
    init_db()
    load_model("churn", "/models/churn-1.0.0.onnx", "1.0.0")
    load_model("churn", "/models/churn-2.0.0.onnx", "2.0.0")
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


# ============================================
# Endpoints
# ============================================
@app.get("/health")
def health():
    return {
        "status": "ok" if MODELS else "degraded",
        "models": {k: v["version"] for k, v in MODELS.items()},
    }

@app.get("/ready")
def ready():
    if not MODELS:
        raise HTTPException(503, "No models loaded")
    return {"status": "ready"}

@app.post("/predict/churn")
def predict_churn(f: ChurnFeatures):
    """Predict customer churn with shape-aware dimension safety and dynamic canary routing."""
    versions = ["1.0.0", "2.0.0"]
    weights = [100, 0]

    config_path = "/data/drift/routing-config.json"
    try:
        if os.path.exists(config_path):
            with open(config_path, "r") as cfg_file:
                cfg = json.load(cfg_file)
                canary_pct = cfg.get("canaryTrafficPercent", 0)
                canary_pct = max(0, min(100, int(canary_pct)))
                weights = [100 - canary_pct, canary_pct]
    except Exception as e:
        print(f"[routing] Error reading config track: {e}")
    
    selected_version = random.choices(versions, weights=weights, k=1)[0]
    registry_key = f"churn:{selected_version}"

    if registry_key not in MODELS:
        registry_key = "churn:1.0.0"
        if registry_key not in MODELS:
            ERRORS.labels(model="churn", error_type="not_loaded").inc()
            raise HTTPException(503, "No valid churn model variants loaded")

    REQUESTS.labels(model="churn").inc()
    s = time.perf_counter()
    try:
        raw_features = {
            "tenure": float(f.tenure),
            "MonthlyCharges": float(f.MonthlyCharges),
            "TotalCharges": float(f.TotalCharges),
            "SeniorCitizen": int(f.SeniorCitizen)
        }
        
        m = MODELS[registry_key]

        # ✅ FIXED: Dynamically adapt feature shape depending on what the ONNX signature requires
        if m["session"] is not None and m["expected_shape"] and m["expected_shape"][1] == 7:
            # High-dimension variant (includes engineered interactions)
            features = [
                raw_features["tenure"],
                raw_features["MonthlyCharges"],
                raw_features["TotalCharges"],
                raw_features["SeniorCitizen"],
                raw_features["tenure"] * raw_features["MonthlyCharges"] / 1000,
                1.0 if raw_features["tenure"] < 12 else 0.0,
                1.0 if raw_features["MonthlyCharges"] > 80 else 0.0,
            ]
        else:
            # Baseline variant (4 features)
            features = [
                raw_features["tenure"],
                raw_features["MonthlyCharges"],
                raw_features["TotalCharges"],
                raw_features["SeniorCitizen"],
            ]

        x = np.array([features], dtype=np.float32)
        
        if m["session"] is None:
            pred = 1 if raw_features["MonthlyCharges"] > 75 else 0
            prob = 0.82 if pred == 1 else 0.14
        else:
            outs = m["session"].run(m["output_names"], {m["input_name"]: x})
            pred = int(outs[0][0])
            prob = float(outs[1][0][1]) if len(outs) > 1 else float(pred)

        PREDICTIONS.labels(
            model=f"churn:v{m['version']}",
            outcome="churn" if pred == 1 else "no_churn",
        ).inc()

        log_prediction_to_db("churn", m["version"], raw_features, pred, prob)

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
    if "iris:1.0.0" not in MODELS:
        ERRORS.labels(model="iris", error_type="not_loaded").inc()
        raise HTTPException(503, "iris model not loaded")

    REQUESTS.labels(model="iris").inc()
    s = time.perf_counter()
    try:
        raw_features = {
            "sepal_length": float(f.sepal_length),
            "sepal_width": float(f.sepal_width),
            "petal_length": float(f.petal_length),
            "petal_width": float(f.petal_width)
        }
        x = np.array([[
            raw_features["sepal_length"],
            raw_features["sepal_width"],
            raw_features["petal_length"],
            raw_features["petal_width"],
        ]], dtype=np.float32)

        m = MODELS["iris:1.0.0"]
        outs = m["session"].run(m["output_names"], {m["input_name"]: x})
        pred = int(outs[0][0])
        prob = float(max(outs[1][0])) if len(outs) > 1 else 1.0

        classes = ["setosa", "versicolor", "virginica"]
        PREDICTIONS.labels(
            model="iris",
            outcome=classes[pred] if pred < 3 else "unknown",
        ).inc()

        log_prediction_to_db("iris", m["version"], raw_features, pred, prob)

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
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)