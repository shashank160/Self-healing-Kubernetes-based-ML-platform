"""
Kubernetes Operator for the MLOps Platform.
Manages Custom ML Lifecycles with Multi-Step Retraining DAG execution patterns.
"""
import os
import json
import time
import logging
import math
import subprocess
from datetime import datetime

import kopf
from kubernetes import client, config
import pg8000.dbapi

# ============================================
# Setup
# ============================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("mlops-operator")

try:
    config.load_incluster_config()
except config.ConfigException:
    config.load_kube_config()

v1 = client.CoreV1Api()
apps_v1 = client.AppsV1Api()
batch_v1 = client.BatchV1Api()
custom_api = client.CustomObjectsApi()
autoscaling_v1 = client.AutoscalingV1Api()

NAMESPACE = os.getenv("OPERATOR_NAMESPACE", "mlops")

# Relational configurations for statistical log scraping
DB_HOST = os.getenv("DB_HOST", "postgres")
DB_USER = "mlops_user"
DB_PASS = "mlops_password"
DB_NAME = "mlops_metadata"


# ============================================
# TrainingJob Controller (Multi-Step DAG Engine)
# ============================================

def auto_trigger_canary(model_name, new_version, current_stable_version="1.0.0"):
    """Tells the cluster to start an A/B canary split test automatically."""
    try:
        canary_manifest = {
            "apiVersion": "mlops.io/v1",
            "kind": "ModelDeployment",
            "metadata": {
                "name": f"{model_name}-deployment".lower(), 
                "namespace": NAMESPACE
            },
            "spec": {
                "modelName": model_name,
                "activeVersion": current_stable_version,
                "canaryVersion": new_version,
                "canaryTrafficPercent": 10  # Automatically start routing 10% traffic
            }
        }
        
        try:
            custom_api.patch_namespaced_custom_object(
                group="mlops.io", version="v1", namespace=NAMESPACE,
                plural="modeldeployments", name=f"{model_name}-deployment".lower(), body=canary_manifest
            )
            logger.info(f"Successfully patched Canary split for model: {model_name} to {new_version}")
        except client.exceptions.ApiException as e:
            if e.status == 404:
                custom_api.create_namespaced_custom_object(
                    group="mlops.io", version="v1", namespace=NAMESPACE,
                    plural="modeldeployments", body=canary_manifest
                )
                logger.info(f"Created fresh ModelDeployment for model: {model_name}")
    except Exception as ex:
        logger.error(f"Automation failed: {ex}")


def create_pipeline_step_job(name, model, step_name, args):
    """Utility to spawn a targeted batch job for a specific DAG task node."""
    job_identifier = f"job-{name}-{step_name}".lower()
    job_manifest = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": job_identifier,
            "namespace": NAMESPACE,
            "labels": {"trainingjob": name, "model": model, "dag-step": step_name},
        },
        "spec": {
            "backoffLimit": 1,
            "activeDeadlineSeconds": 300,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "containers": [
                        {
                            "name": "executor",
                            "image": "churn-trainer:v1",
                            "imagePullPolicy": "Never",
                            "args": args,
                            "env": [
                                {"name": "MLFLOW_TRACKING_URI", "value": "http://mlflow.mlops.svc.cluster.local:5000"},
                                {"name": "CURRENT_DAG_STEP", "value": step_name}
                            ],
                            "volumeMounts": [{"name": "artifacts", "mountPath": "/data"}],
                        }
                    ],
                    "volumes": [{"name": "artifacts", "hostPath": {"path": "/tmp/mlops-shared-data", "type": "DirectoryOrCreate"}}],
                }
            },
        },
    }
    batch_v1.create_namespaced_job(NAMESPACE, job_manifest)
    logger.info(f"[DAG] Spawned Step Job Node: {job_identifier}")


@kopf.on.create("mlops.io", "v1", "trainingjobs")
def trainingjob_created(spec, name, namespace, **kwargs):
    """Starts the DAG by spawning Step 1: DataPull."""
    model = spec.get("modelName", "churn")
    version = spec.get("targetVersion", "2.0.0")
    
    step_name = "datapull"
    train_mode = "retrain" if spec.get("triggeredBy") == "drift" else "train"
    args = [model, train_mode, version]
    
    try:
        create_pipeline_step_job(name, model, step_name, args)
        return {
            "phase": "Running",
            "currentStep": "datapull",
            "startTime": datetime.utcnow().isoformat() + "Z",
            "message": "DAG Chained Pipeline Initialized: Step 1 (datapull) Running.",
        }
    except client.ApiException as e:
        if e.status == 409:
            return {"phase": "Running", "currentStep": "datapull", "message": "Step Job already running"}
        return {"phase": "Failed", "message": str(e)}


@kopf.timer("mlops.io", "v1", "trainingjobs", interval=10.0)
def trainingjob_watch(spec, status, name, namespace, patch, **kwargs):
    """Monitors running pipeline nodes and dynamically schedules successive nodes."""
    status = status or {}
    
    created_sub_status = status.get("trainingjob_created", {})
    phase = status.get("phase") or created_sub_status.get("phase")
    current_step = status.get("currentStep") or created_sub_status.get("currentStep")

    if phase != "Running" or not current_step:
        return

    model = spec.get("modelName", "churn")
    version = spec.get("targetVersion", "2.0.0")
    active_job_name = f"job-{name}-{current_step}".lower()

    try:
        job = batch_v1.read_namespaced_job(active_job_name, NAMESPACE)
    except client.ApiException as e:
        if e.status == 404:
            return
        raise

    if job.status.failed:
        logger.error(f"[DAG] Pipeline Node Failed at step: {current_step}")
        patch.status["phase"] = "Failed"
        patch.status["message"] = f"DAG sequence execution aborted at node: {current_step}"
        return

    if job.status.succeeded:
        if current_step == "datapull":
            next_step = "train"
            next_args = [model, "train", version]
            create_pipeline_step_job(name, model, next_step, next_args)
            
            patch.status["phase"] = "Running"
            patch.status["currentStep"] = "train"
            patch.status["message"] = "Step 1 complete. Chaining Step 2 (train) Node."
            logger.info(f"[DAG] Step 1 complete. Transitioning {name} to train step.")

        elif current_step == "evaluate":
            # 1. Read historical best accuracy from the shared volume
            best_historical_accuracy = 0.80  # Default floor
            meta_path = "/data/churn-metadata.json"
            
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r") as f:
                        meta = json.load(f)
                        best_historical_accuracy = float(meta.get("accuracy", 0.80))
                except Exception as e:
                    logger.warning(f"Could not read metadata: {e}")

            # 2. Compare against threshold AND the historical champion
            threshold = float(spec.get("qualityGate", {}).get("minAccuracy", 0.80))
            
            if accuracy < threshold or accuracy < best_historical_accuracy:
                patch.status["phase"] = "Failed"
                patch.status["currentStep"] = "evaluate"
                patch.status["accuracy"] = accuracy
                patch.status["message"] = f"Rejected: Accuracy {accuracy:.2%} is below threshold ({threshold:.2%}) or historical best ({best_historical_accuracy:.2%})"
                logger.error(f"[DAG] Quality gate failure: model performance regression.")
                return

            # 3. If passed, trigger canary
            auto_trigger_canary(model_name=model, new_version=f"v{version}")

            patch.status["phase"] = "Succeeded"
            patch.status["currentStep"] = "complete"
            patch.status["accuracy"] = accuracy
            patch.status["completionTime"] = datetime.utcnow().isoformat() + "Z"
            patch.status["message"] = f"DAG Execution Pipeline Succeeded. Verified model accuracy: {accuracy:.4f}"
            logger.info(f"[DAG] Pipeline {name} successfully completed all steps!")

# ============================================
# MLModel Controller
# ============================================
@kopf.on.create("mlops.io", "v1", "mlmodels")
@kopf.on.update("mlops.io", "v1", "mlmodels")
def mlmodel_register(spec, name, namespace, **kwargs):
    version = spec.get("version", "1.0.0")
    accuracy = spec.get("accuracy", 0.0)
    return {
        "stage": "Registered",
        "message": f"{name}:{version} registered (acc={accuracy:.2%})",
        "registeredAt": datetime.utcnow().isoformat() + "Z",
    }


# ============================================
# ModelDeployment Controller (Dynamic Auto-Scaling)
# ============================================
@kopf.on.create("mlops.io", "v1", "modeldeployments")
@kopf.on.update("mlops.io", "v1", "modeldeployments")
def deployment_reconcile(spec, name, namespace, **kwargs):
    active = spec.get("activeVersion", "1.0.0")
    canary = spec.get("canaryVersion")
    traffic = spec.get("canaryTrafficPercent", 0)
    model_name = spec.get("modelName", name)
    
    svc_name = f"{model_name}-inference-service".lower()
    dep_name = f"{model_name}-inference-deployment".lower()
    hpa_name = f"{model_name}-inference-hpa".lower()

    deployment_manifest = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": dep_name, "namespace": NAMESPACE},
        "spec": {
            "replicas": 1,
            "selector": {"matchLabels": {"app": dep_name}},
            "template": {
                "metadata": {"labels": {"app": dep_name, "model": model_name, "version": active}},
                "spec": {
                    "containers": [
                        {
                            "name": "inference-engine",
                            "image": "churn-inference:v1",
                            "imagePullPolicy": "Never",
                            "ports": [{"containerPort": 8080}],
                            "env": [
                                {"name": "MODEL_NAME", "value": model_name},
                                {"name": "ACTIVE_VERSION", "value": active},
                                {"name": "DB_HOST", "value": DB_HOST}
                            ],
                            "volumeMounts": [
                                {"name": "models", "mountPath": "/models"},
                                {"name": "data", "mountPath": "/data"}
                            ],
                            "resources": {
                                "requests": {"cpu": "100m", "memory": "128Mi"},
                                "limits": {"cpu": "300m", "memory": "256Mi"}
                            }
                        }
                    ],
                    "volumes": [
                        {"name": "models", "hostPath": {"path": "/tmp/mlops-shared-data", "type": "DirectoryOrCreate"}},
                        {"name": "data", "hostPath": {"path": "/tmp/mlops-shared-data", "type": "DirectoryOrCreate"}}
                    ]
                }
            }
        }
    }

    service_manifest = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": svc_name, "namespace": NAMESPACE},
        "spec": {
            "ports": [{"port": 8080, "targetPort": 8080}],
            "selector": {"app": dep_name}
        }
    }

    hpa_manifest = {
        "apiVersion": "autoscaling/v1",
        "kind": "HorizontalPodAutoscaler",
        "metadata": {"name": hpa_name, "namespace": NAMESPACE},
        "spec": {
            "scaleTargetRef": {"apiVersion": "apps/v1", "kind": "Deployment", "name": dep_name},
            "minReplicas": 1,
            "maxReplicas": 4,
            "targetCPUUtilizationPercentage": 75
        }
    }

    try:
        try:
            apps_v1.create_namespaced_deployment(NAMESPACE, deployment_manifest)
        except client.ApiException as e:
            if e.status == 409:
                apps_v1.patch_namespaced_deployment(dep_name, NAMESPACE, deployment_manifest)
            else: raise

        try:
            v1.create_namespaced_service(NAMESPACE, service_manifest)
        except client.ApiException as e:
            if e.status != 409: raise

        try:
            autoscaling_v1.create_namespaced_horizontal_pod_autoscaler(NAMESPACE, hpa_manifest)
        except client.ApiException as e:
            if e.status == 409:
                autoscaling_v1.patch_namespaced_horizontal_pod_autoscaler(hpa_name, NAMESPACE, hpa_manifest)
            else: raise

    except Exception as ex:
        logger.error(f"Reconciliation error: {ex}")
        return {"phase": "Failed", "message": str(ex)}

    phase = "CanaryEvaluating" if canary and traffic > 0 else "Active"
    return {
        "phase": phase,
        "activeVersion": active,
        "canaryVersion": canary,
        "message": f"v{active} reconciled with operational scaling metrics.",
    }


def _two_proportion_ztest(s1, n1, s2, n2):
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    p1, p2 = s1 / n1, s2 / n2
    p_pool = (s1 + s2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0, p1 - p2
    z = (p1 - p2) / se
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return p, p1 - p2


@kopf.timer("mlops.io", "v1", "modeldeployments", interval=30.0)
def canary_evaluator(spec, status, name, namespace, **kwargs):
    status = status or {}
    canary = status.get("canaryVersion")
    if not canary:
        return {}
    active_version = status.get("activeVersion", "1.0.0")
    model_name = spec.get("modelName", name)
    traffic = int(spec.get("canaryTrafficPercent", 10))

    traffic_config_path = "/data/drift/routing-config.json"
    try:
        os.makedirs(os.path.dirname(traffic_config_path), exist_ok=True)
        with open(traffic_config_path, "w") as f:
            json.dump({
                "modelName": model_name,
                "canaryVersion": canary,
                "canaryTrafficPercent": traffic,
            }, f)
    except Exception as e:
        logger.warning(f"routing config write failed: {e}")

    base_succ = base_n = cand_succ = cand_n = 0
    try:
        conn = pg8000.dbapi.connect(host=DB_HOST, user=DB_USER, password=DB_PASS, database=DB_NAME, port=5432)
        cursor = conn.cursor()
        cursor.execute("SELECT version, prediction, probability FROM predictions_log WHERE model_name = :1", [model_name])
        rows = cursor.fetchall()
        conn.close()

        for row in rows:
            v, pred, prob = row[0], int(row[1]), float(row[2])
            is_success = (pred == 1 and prob > 0.5) or (pred == 0 and prob <= 0.5)
            
            if v == canary:
                cand_n += 1
                if is_success: cand_succ += 1
            elif v == active_version:
                base_n += 1
                if is_success: base_succ += 1
    except Exception as e:
        logger.warning(f"[Canary-Eval DB Error] {e}")

    min_n = 50
    if base_n < min_n or cand_n < min_n:
        return {
            "phase": "CanaryEvaluating",
            "activeVersion": active_version,
            "canaryVersion": canary,
            "canaryTrafficPercent": traffic,
            "samplesBaseline": base_n,
            "samplesCandidate": cand_n,
            "message": f"Collecting metrics inside DB: {base_n}/{min_n} baseline, {cand_n}/{min_n} candidate.",
        }

    p_value, delta = _two_proportion_ztest(base_succ, base_n, cand_succ, cand_n)
    if abs(delta) >= 0.02 and p_value < 0.05 and delta > 0:
        with open(traffic_config_path, "w") as f:
            json.dump({"modelName": model_name, "canaryVersion": canary, "canaryTrafficPercent": 100}, f)
        return {
            "phase": "Promoted",
            "activeVersion": canary,
            "canaryVersion": None,
            "canaryTrafficPercent": 100,
            "message": f"Promoted v{canary} via DB metrics: delta={delta:.3f} p={p_value:.4f}",
        }

    return {
        "phase": "CanaryEvaluating",
        "activeVersion": active_version,
        "canaryVersion": canary,
        "canaryTrafficPercent": traffic,
        "message": f"Evaluating variations in DB: delta={delta:.3f} p={p_value:.4f}",
    }


# ============================================
# DriftDetector Controller (Self-Healing Trigger)
# ============================================
@kopf.on.create("mlops.io", "v1", "driftdetectors")
def driftdetector_create(spec, name, namespace, **kwargs):
    return {"lastRun": None, "maxSeverity": "none", "maxScore": 0.0, "features": {}}


@kopf.timer("mlops.io", "v1", "driftdetectors", interval=60.0)
def drift_check(spec, status, name, namespace, **kwargs):
    status = status or {}
    model = spec.get("modelName", "churn")
    auto_retrain = spec.get("autoRetrain", True)

    try:
        result = subprocess.run(
            [
                "python3",
                "/app/plat_operator/operator_drift.py",
                f"/data/{model}-baseline.pkl",
                "0.1",
                "0.25",
            ],
            capture_output=True, text=True, timeout=30,
        )
        drift_result = {"maxSeverity": "none", "maxScore": 0.0, "features": {}}
        if result.stdout:
            for line in result.stdout.split("\n"):
                if line.startswith("DRIFT_RESULT="):
                    drift_result = json.loads(line.split("=", 1)[1])
                    break
    except Exception as e:
        logger.error(f"Drift engine error: {e}")
        return {"lastRun": datetime.utcnow().isoformat() + "Z", "maxSeverity": "error", "message": str(e)}

    max_sev = drift_result.get("maxSeverity", "none")
    response = {
        "lastRun": datetime.utcnow().isoformat() + "Z",
        "maxSeverity": max_sev,
        "maxScore": drift_result.get("maxScore", 0),
        "features": drift_result.get("features", {}),
    }

    try:
        os.makedirs("/data/drift", exist_ok=True)
        with open("/data/drift/drift_history.jsonl", "a") as f:
            f.write(json.dumps({
                "ts": response["lastRun"],
                "model": model,
                "psi": response["maxScore"],
                "severity": max_sev,
            }) + "\n")
    except Exception as e:
        logger.debug(f"drift history write failed: {e}")

    if max_sev == "critical" and auto_retrain:
        try:
            tj_name = f"auto-drift-{int(time.time())}"
            tj_manifest = {
                "apiVersion": "mlops.io/v1",
                "kind": "TrainingJob",
                "metadata": {"name": tj_name, "namespace": NAMESPACE},
                "spec": {"modelName": model, "targetVersion": "2.0.0", "triggeredBy": "drift"}
            }
            custom_api.create_namespaced_custom_object(
                "mlops.io", "v1", NAMESPACE, "trainingjobs", tj_manifest
            )
            response["message"] = f"Critical deviation detected. Retraining DAG triggered via {tj_name}."
        except Exception as ex:
            response["message"] = f"Drift found but DAG trigger initialization failed: {ex}"

    return response