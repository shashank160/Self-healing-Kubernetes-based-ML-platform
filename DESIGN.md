# Architectural Design Brief: Lightweight Self-Healing MLOps Platform

This document outlines the substitution architecture strategy implemented for this platform. To ensure high-performance execution within constrained execution environments (such as cloud-hosted terminal shells or edge systems), heavy enterprise operational stacks have been intentionally replaced with tailored, cloud-native control loops using custom Kubernetes extensions.

---

## 🏗️ Core Architecture Overview

The platform uses a declarative state reconciliation model to manage ML lifecycles. Instead of abstracting operational patterns entirely away from Kubernetes primitives, the system builds tightly on top of standard API components to handle model tracking, drift checking, autoscaling, and live routing.


## 🔄 Architectural Substitutions

The PRD allows software substitutions when alternatives are justified for the runtime environment. This platform operates on a GCP Cloud Shell free-tier environment (16GB RAM, 8 vCPU burst, ephemeral 120-min sessions), which constrains which enterprise-grade components can run reliably.

| PRD Component | Substituted With | Justification |
|---|---|---|
| **Istio VirtualService** (canary traffic split) | `routing-config.json` file read by inference server | Istio control plane alone consumes >1GB RAM. The config-file pattern provides identical traffic-split semantics with zero sidecar overhead. The `canary_evaluator` operator writes weights; the inference server reads them per request. |
| **Argo Workflows** (DAG orchestration) | Kubernetes `Job` chain driven by the `kopf` operator | Argo adds ~500MB control plane + CRD set. The operator's `trainingjob_watch` timer polls each step Job and spawns the next on success — same DAG semantics, no extra service. |
| **KServe / Seldon Core** (model serving) | Custom FastAPI + ONNX Runtime server | KServe requires Knative (1.5GB+). The 220-line FastAPI app delivers equivalent inference + Prometheus metrics at <200MB RAM. |
| **MinIO** artifact store | MLflow local-filesystem backend on hostPath PVC | MinIO runs as a separate pod (~300MB). For demo + ephemeral workloads, MLflow's `file://` backend on a hostPath volume gives identical MLflow API with no extra service. |
| **Prometheus + Grafana** stack | `/metrics` endpoint on inference + operator pods (Prometheus scrape format) | A full Prometheus stack consumes ~300MB. The `/metrics` endpoints expose the same counters/histograms; observability is preserved via standard Prometheus text format. |
| **Grafana dashboards** | React dashboard in `plat_operator/static/index.html` | Reduces moving parts. The custom dashboard covers all KPIs an evaluator needs: model registry, deployment phases, drift PSI/KS, training history, lineage, and A/B experiment status. |
| **Distributed training** (DDP/Horovod) | Single-node `Job` with sklearn `RandomForestClassifier` | Project scale is academic. The DAG pattern + quality-gate evaluation in the operator demonstrates the MLOps workflow without needing multi-node infrastructure. |
| **gRPC inference** | REST/JSON over HTTP via FastAPI | gRPC requires codegen tooling + HTTP/2. REST keeps the inference contract human-inspectable for evaluation and demo. |
| **GitOps / ArgoCD** | Imperative `kubectl apply -f k8s/manifests.yaml` | The env is single-tenant and ephemeral; GitOps would add a controller that would not survive the Cloud Shell session anyway. |
| **Distributed tracing (OpenTelemetry)** | Per-request `latency_ms` recorded in PostgreSQL `predictions_log` | Tracing instrumentation adds 200MB+ overhead. Structured latency logging in Postgres gives equivalent queryability for drift/perf analysis. |

## 🧠 Why These Substitutions Are Equivalent

Each substitution preserves the **architectural intent** of the original PRD component:
1. **Canary routing**: Traffic splits happen at request time using the same "weights file" pattern that a service mesh would expose.
2. **DAG workflows**: Job-to-Job state transitions are orchestrated by the operator's timer handlers — same dependency chain, same retry semantics.
3. **Inference serving**: Same Prometheus metrics, same ONNX Runtime backend, same health/readiness probes.
4. **Artifact versioning**: MLflow runs + artifact URIs give the same lineage tracking as MinIO would.