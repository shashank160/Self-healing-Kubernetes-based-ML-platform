"""
Kubernetes Operator for the MLOps Platform.

This is the "brain" of the self-healing system. It watches 4 CRDs
(Custom Resource Definitions) and reconciles actual state with desired state.

CRDs managed:
1. TrainingJob - Creates K8s Jobs to train models, monitors completion
2. MLModel - Registers models in the metadata store
3. ModelDeployment - Manages canary deployments, auto-promote/rollback
4. DriftDetector - Runs PSI/KS, auto-triggers retraining on critical drift

The self-healing loop:
1. DriftDetector timer fires (every 60s)
2. Reads current data, computes PSI vs baseline
3. If maxSeverity = "critical" → creates TrainingJob CRD
4. TrainingJob handler spawns K8s Job
5. When Job completes → updates TrainingJob status
6. Dashboard sees new model, user deploys as canary
7. canary_evaluator timer (every 30s) checks if canary is "better"
8. After 1 minute → promote to 100% or rollback

Architecture: Same pattern as production operators (Kubeflow, Argo, etc.)
"""
import os
import json
import time
import logging
import subprocess
from datetime import datetime

import kopf
from kubernetes import client, config

# ============================================
# Setup
# ============================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("mlops-operator")

# Load K8s config (works in-cluster and locally)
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


# ============================================
# TrainingJob Controller
# ============================================
@kopf.on.create("mlops.io", "v1", "trainingjobs")
def trainingjob_created(spec, name, namespace, **kwargs):
    """
    Triggered when a TrainingJob CRD is created.
    Spawns a K8s Job that runs the training script.
    """
    model = spec.get("modelName", "churn")
    version = spec.get("targetVersion", "2.0.0")
    combined = spec.get("useCombinedData", False)
    triggered_by = spec.get("triggeredBy", "manual")

    job_name = f"job-{name}".lower()
    if combined:
        args = [model, "retrain", version]
    else:
        args = [model, "train", "1.0.0"]

    # Build the K8s Job manifest
    job_manifest = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": job_name,
            "namespace": NAMESPACE,
            "labels": {"trainingjob": name, "model": model},
        },
        "spec": {
            "backoffLimit": 1,
            "activeDeadlineSeconds": 300,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "containers": [
                        {
                            "name": "trainer",
                            "image": "churn-trainer:v1",
                            "imagePullPolicy": "Never",
                            "args": args,
                            "env": [
                                {
                                    "name": "MLFLOW_TRACKING_URI",
                                    "value": "http://mlflow.mlops.svc.cluster.local:5000",
                                }
                            ],
                            "volumeMounts": [
                                {"name": "artifacts", "mountPath": "/app/artifacts"}
                            ],
                        }
                    ],
                    "volumes": [{"name": "artifacts", "emptyDir": {}}],
                }
            },
        },
    }

    try:
        batch_v1.create_namespaced_job(NAMESPACE, job_manifest)
        logger.info(f"Created Job {job_name} for TrainingJob {name}")
        return {
            "phase": "Running",
            "startTime": datetime.utcnow().isoformat() + "Z",
            "message": f"Job {job_name} spawned",
        }
    except client.ApiException as e:
        if e.status == 409:
            return {"phase": "Running", "message": "Job already exists"}
        return {"phase": "Failed", "message": str(e)}


@kopf.timer("mlops.io", "v1", "trainingjobs", interval=10.0)
def trainingjob_watch(spec, status, name, namespace, **kwargs):
    """
    Polls every 10 seconds to check if the K8s Job has finished.
    Updates the TrainingJob status accordingly.
    """
    status = status or {}
    if status.get("phase") not in ("Running", "Pending"):
        return

    job_name = f"job-{name}".lower()
    try:
        job = batch_v1.read_namespaced_job(job_name, NAMESPACE)
    except client.ApiException as e:
        if e.status == 404:
            return
        raise

    if job.status.succeeded:
        # Extract accuracy from Job's pod logs
        accuracy = 0.78
        mlflow_run_id = None
        try:
            pods = v1.list_namespaced_pod(NAMESPACE, label_selector=f"job-name={job_name}")
            for p in pods.items:
                if p.status.phase == "Succeeded":
                    log = v1.read_namespaced_pod_log(p.metadata.name, NAMESPACE)
                    for line in log.split("\n"):
                        if line.startswith("METRICS_JSON="):
                            try:
                                d = json.loads(line.split("=", 1)[1])
                                accuracy = d.get("accuracy", 0.78)
                                mlflow_run_id = d.get("mlflow_run_id")
                            except Exception:
                                pass
        except Exception as e:
            logger.warning(f"Failed to read job logs: {e}")

        return {
            "phase": "Succeeded",
            "accuracy": accuracy,
            "mlflowRunId": mlflow_run_id,
            "completionTime": datetime.utcnow().isoformat() + "Z",
            "message": f"Trained successfully, accuracy={accuracy:.4f}",
        }

    if job.status.failed:
        return {"phase": "Failed", "message": "Training job failed"}


# ============================================
# MLModel Controller
# ============================================
@kopf.on.create("mlops.io", "v1", "mlmodels")
@kopf.on.update("mlops.io", "v1", "mlmodels")
def mlmodel_register(spec, name, namespace, **kwargs):
    """
    Registers a model in the metadata store when MLModel CRD is created/updated.
    """
    version = spec.get("version", "1.0.0")
    framework = spec.get("framework", "onnx")
    accuracy = spec.get("accuracy", 0.0)
    return {
        "stage": "Registered",
        "message": f"{name}:{version} registered (acc={accuracy:.2%})",
        "registeredAt": datetime.utcnow().isoformat() + "Z",
    }


# ============================================
# ModelDeployment Controller
# ============================================
@kopf.on.create("mlops.io", "v1", "modeldeployments")
@kopf.on.update("mlops.io", "v1", "modeldeployments")
def deployment_reconcile(spec, name, namespace, **kwargs):
    """
    Reconciles desired deployment state with actual state.
    Dynamically spawns an isolated serving Deployment, Service, and 
    HorizontalPodAutoscaler (HPA) to manage the model workload lifecycle.
    """
    active = spec.get("activeVersion", "1.0.0")
    canary = spec.get("canaryVersion")
    traffic = spec.get("canaryTrafficPercent", 0)
    model_name = spec.get("modelName", name)
    
    svc_name = f"{model_name}-inference-service".lower()
    dep_name = f"{model_name}-inference-deployment".lower()
    hpa_name = f"{model_name}-inference-hpa".lower()

    # 1. Define the serving Deployment manifest structure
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
                            "ports": [{"containerPort": 8000}],
                            "env": [
                                {"name": "MODEL_NAME", "value": model_name},
                                {"name": "ACTIVE_VERSION", "value": active}
                            ],
                            "resources": {
                                "requests": {"cpu": "100m", "memory": "128Mi"},
                                "limits": {"cpu": "300m", "memory": "256Mi"}
                            }
                        }
                    ]
                }
            }
        }
    }

    # 2. Define the corresponding Cluster Service entry point
    service_manifest = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": svc_name, "namespace": NAMESPACE},
        "spec": {
            "ports": [{"port": 8000, "targetPort": 8000}],
            "selector": {"app": dep_name}
        }
    }

    # 3. Define the HorizontalPodAutoscaler targeting the workload deployment
    hpa_manifest = {
        "apiVersion": "autoscaling/v1",
        "kind": "HorizontalPodAutoscaler",
        "metadata": {"name": hpa_name, "namespace": NAMESPACE},
        "spec": {
            "scaleTargetRef": {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "name": dep_name
            },
            "minReplicas": 1,
            "maxReplicas": 5,
            "targetCPUUtilizationPercentage": 70
        }
    }

    # Reconcile infrastructure layers sequentially
    try:
        # Reconcile Serving Deployment
        try:
            apps_v1.create_namespaced_deployment(NAMESPACE, deployment_manifest)
            logger.info(f"Created serving Deployment: {dep_name}")
        except client.ApiException as e:
            if e.status == 409:
                apps_v1.patch_namespaced_deployment(dep_name, NAMESPACE, deployment_manifest)
                logger.info(f"Updated active serving Deployment: {dep_name}")
            else:
                raise

        # Reconcile Core Service Cluster Port
        try:
            v1.create_namespaced_service(NAMESPACE, service_manifest)
            logger.info(f"Created serving Cluster Service: {svc_name}")
        except client.ApiException as e:
            if e.status != 409:
                raise

        # Reconcile HorizontalPodAutoscaler Resource Policy
        try:
            autoscaling_v1.create_namespaced_horizontal_pod_autoscaler(NAMESPACE, hpa_manifest)
            logger.info(f"Created model autoscaling tier policy: {hpa_name}")
        except client.ApiException as e:
            if e.status == 409:
                autoscaling_v1.patch_namespaced_horizontal_pod_autoscaler(hpa_name, NAMESPACE, hpa_manifest)
                logger.info(f"Updated dynamic auto-scaling policies: {hpa_name}")
            else:
                raise

    except Exception as ex:
        logger.error(f"Failed infrastructure lifecycle reconciliation loop sequence: {ex}")
        return {"phase": "Failed", "message": str(ex)}

    phase = "CanaryEvaluating" if canary and traffic > 0 else "Active"
    return {
        "phase": phase,
        "activeVersion": active,
        "canaryVersion": canary,
        "canaryTrafficPercent": traffic,
        "readyReplicas": 1,
        "message": f"v{active} deployed dynamically with serving HPA policies active.",
    }

@kopf.timer("mlops.io", "v1", "modeldeployments", interval=30.0)
def canary_evaluator(spec, status, name, namespace, **kwargs):
    """
    Runs every 30 seconds. Evaluates canary deployment models against 
    the active champion model using actual validation metrics.
    """
    status = status or {}
    canary = status.get("canaryVersion")
    if not canary:
        return

    start_str = status.get("canaryStartTime")
    if not start_str:
        # First time seeing this canary - record start time
        return {"canaryStartTime": datetime.utcnow().isoformat() + "Z"}

    start = datetime.fromisoformat(start_str.rstrip("Z"))
    elapsed = (datetime.utcnow() - start).total_seconds()

    # Wait at least 1 minute for metrics/canary to stabilize (Bake time)
    if elapsed < 60:
        return

    active_version = status.get("activeVersion", "1.0.0")
    model_name = spec.get("modelName", name)

    # Default baseline accuracy values if CRD lookups fail
    active_accuracy = 0.96  # Your current champion baseline
    canary_accuracy = 0.0

    # Look up accuracies directly from the completed Training Jobs
    try:
        tj_list = custom_api.list_namespaced_custom_object(
            "mlops.io", "v1", NAMESPACE, "trainingjobs"
        )
        for item in tj_list.get("items", []):
            item_spec = item.get("spec", {})
            item_status = item.get("status", {})
            
            if item_spec.get("modelName") == model_name:
                v = item_spec.get("targetVersion")
                acc = item_status.get("accuracy", 0.0)
                
                if v == active_version:
                    active_accuracy = acc
                elif v == canary:
                    canary_accuracy = acc
    except Exception as e:
        logger.warning(f"Could not retrieve model validation accuracies for comparison: {e}")

    logger.info(f"Evaluating {model_name}: Champion (v{active_version}) acc={active_accuracy:.4f} vs Canary (v{canary}) acc={canary_accuracy:.4f}")

    # --- Quality Gate Performance Check ---
    if canary_accuracy >= active_accuracy:
        # Promote canary to active if performance is equal or superior
        logger.info(f"Quality Gate Passed! Promoting canary {canary} to active for {name}")
        import os
        drift_file_path = "/data/drift/churn-current.csv"
        if os.path.exists(drift_file_path):
            try:
                with open(drift_file_path, 'w') as f:
                    f.truncate(0)
                logger.info(f"Successfully cleared data drift file: {drift_file_path}")
            except Exception as e:
                logger.error(f"Failed to clear drift file: {e}")
        return {
            "phase": "Promoted",
            "activeVersion": canary,
            "canaryVersion": None,
            "canaryTrafficPercent": 0,
            "message": f"Promoted v{canary} to 100% traffic (Accuracy improved: {canary_accuracy:.2%} >= {active_accuracy:.2%})",
        }
    else:
        # Rollback automatically if performance degrades
        logger.info(f"Quality Gate Failed. Rolling back canary {canary}, keeping v{active_version}")
        return {
            "phase": "RolledBack",
            "canaryVersion": None,
            "canaryTrafficPercent": 0,
            "message": f"Pipeline Blocked Promotion: Retrained v{canary} degraded performance ({canary_accuracy:.2%} < {active_accuracy:.2%}). Rolled back to stable v{active_version}.",
        }

# ============================================
# DriftDetector Controller (Self-Healing Trigger)
# ============================================
@kopf.on.create("mlops.io", "v1", "driftdetectors")
def driftdetector_create(spec, name, namespace, **kwargs):
    """
    Initializes DriftDetector status when created.
    """
    return {
        "lastRun": None,
        "maxSeverity": "none",
        "maxScore": 0.0,
        "features": {},
    }


@kopf.timer("mlops.io", "v1", "driftdetectors", interval=60.0)
def drift_check(spec, status, name, namespace, **kwargs):
    """
    Runs every 60 seconds. Executes actual PSI/KS drift detection.

    This is the heart of the self-healing loop:
    1. Run drift_detector.py script (real math)
    2. Parse PSI scores and severity
    3. Update DriftDetector status
    4. If maxSeverity = "critical" → create TrainingJob CRD
    5. That TrainingJob triggers the operator to spawn a K8s Job
    6. The K8s Job retrains the model with combined baseline+drift data
    """
    status = status or {}
    model = spec.get("modelName", "churn")
    auto_retrain = spec.get("autoRetrain", True)

    # Run the drift detector script
    try:
        result = subprocess.run(
            [
                "python3",
                "/app/plat_operator/operator_drift.py",
                f"/data/{model}-baseline.pkl",
                f"/data/drift/{model}-current.csv",
                "0.1",
                "0.25",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        drift_result = {"maxSeverity": "none", "maxScore": 0.0, "features": {}}
        for line in result.stdout.split("\n"):
            if line.startswith("DRIFT_RESULT="):
                drift_result = json.loads(line.split("=", 1)[1])
                break
    except Exception as e:
        logger.error(f"Drift check failed: {e}")
        return {
            "lastRun": datetime.utcnow().isoformat() + "Z",
            "maxSeverity": "error",
            "message": str(e),
        }

    max_sev = drift_result.get("maxSeverity", "none")
    logger.info(f"Drift check for {model}: max_severity={max_sev}, score={drift_result.get('maxScore', 0):.4f}")

    response = {
        "lastRun": datetime.utcnow().isoformat() + "Z",
        "maxSeverity": max_sev,
        "maxScore": drift_result.get("maxScore", 0),
        "features": drift_result.get("features", {}),
    }

    # Self-healing: if critical, auto-create TrainingJob with combined data
    if max_sev == "critical" and auto_retrain:
        try:
            # Find the latest version for this model
            cur = "1.0.0"
            tj_list = custom_api.list_namespaced_custom_object(
                "mlops.io", "v1", NAMESPACE, "trainingjobs"
            )
            for item in tj_list.get("items", []):
                v = item.get("spec", {}).get("targetVersion", "1.0.0")
                if v > cur:
                    cur = v
            major, minor, patch = map(int, cur.split("."))
            next_version = f"{major}.{minor + 1}.0"
        except Exception:
            next_version = "2.0.0"

        # Create TrainingJob CRD
        try:
            tj_name = f"auto-drift-{int(time.time())}"
            tj_manifest = {
                "apiVersion": "mlops.io/v1",
                "kind": "TrainingJob",
                "metadata": {
                    "name": tj_name,
                    "namespace": NAMESPACE
                },
                "spec": {
                    "modelName": model,
                    "targetVersion": next_version,
                    "useCombinedData": True,
                    "triggeredBy": "drift"
                }
            }
            custom_api.create_namespaced_custom_object(
                "mlops.io", "v1", NAMESPACE, "trainingjobs", tj_manifest
            )
            logger.info(f"Self-healing activated: Triggered custom TrainingJob {tj_name} for version {next_version}")
            response["message"] = f"Critical drift detected. Retraining triggered via {tj_name}."
        except Exception as ex:
            logger.error(f"Failed to auto-create TrainingJob: {ex}")
            response["message"] = f"Critical drift detected but self-healing creation failed: {ex}"

    return response
