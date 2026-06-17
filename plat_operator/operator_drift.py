"""
Standalone drift detection script reading production logs from PostgreSQL.

Used by:
1. The operator's drift_check handler (every 60s, in-process)
2. The K8s CronJob (every 5 min, as a separate Job)

Computes Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) test
for each feature in the baseline distribution against recent database transactions.
"""
import os
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from scipy import stats
import pg8000.dbapi

def psi(reference, current, n_bins=10, eps=1e-6):
    """Calculate Population Stability Index (PSI)."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)

    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]

    if len(ref) < 10 or len(cur) < 10:
        return 0.0

    edges = np.quantile(ref, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0

    edges[0] = min(edges[0], ref.min()) - 1e-9
    edges[-1] = max(edges[-1], ref.max()) + 1e-9

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.where(ref_counts == 0, eps, ref_counts / len(ref))
    cur_pct = np.where(cur_counts == 0, eps, cur_counts / len(cur))

    psi_values = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    return float(np.sum(psi_values))


def ks_test(reference, current):
    """Two-sample Kolmogorov-Smirnov test."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]

    if len(ref) < 10 or len(cur) < 10:
        return 0.0, 1.0

    result = stats.ks_2samp(ref, cur)
    return float(result.statistic), float(result.pvalue)

def jensen_shannon_divergence(reference, current, bins=20, eps=1e-10):
    """Symmetric, bounded [0,1] divergence between two feature distributions."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if ref.size == 0 or cur.size == 0:
        return 0.0
    lo, hi = min(ref.min(), cur.min()), max(ref.max(), cur.max())
    if hi == lo:
        return 0.0
    p, _ = np.histogram(ref, bins=bins, range=(lo, hi), density=False)
    q, _ = np.histogram(cur, bins=bins, range=(lo, hi), density=False)
    p = p.astype(float) + eps
    q = q.astype(float) + eps
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))

def js_severity(js):
    if js < 0.05: return "none"
    if js < 0.15: return "warning"
    return "critical"

def classify_severity(psi_score, warning=0.1, critical=0.25):
    if psi_score >= critical:
        return "critical"
    if psi_score >= warning:
        return "warning"
    return "none"


def main():
    # Parse command-line arguments
    baseline_path = sys.argv[1] if len(sys.argv) > 1 else "/data/churn-baseline.pkl"
    warning_threshold = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
    critical_threshold = float(sys.argv[4]) if len(sys.argv) > 4 else 0.25

    # Check if baseline file profile exists
    if not Path(baseline_path).exists():
        print(json.dumps({
            "error": "baseline not found",
            "maxSeverity": "none",
            "path": baseline_path,
        }))
        return

    DB_HOST = os.getenv("DB_HOST", "postgres")
    DB_USER = "mlops_user"
    DB_PASS = "mlops_password"
    DB_NAME = "mlops_metadata"

# REPLACE the PG8000 connection block in operator_drift.py with this:
    try:
        # Instead of PG, read the latest production logs saved in a JSONL file
        log_path = "/data/drift/predictions.jsonl"
        if not os.path.exists(log_path):
             return
        
        # Read the logs from your shared volume
        parsed_features = []
        with open(log_path, "r") as f:
            for line in f:
                parsed_features.append(json.loads(line))
        cur_df = pd.DataFrame(parsed_features)
        cur_df.columns = [c.lower() for c in cur_df.columns]
    except Exception as e:
        print(json.dumps({
            "error": f"Failed reading from local data store: {str(e)}",
            "maxSeverity": "none",
        }))
        return
    # Load baseline distributions
    baseline = joblib.load(baseline_path)

    result = {
        "features": {},
        "maxSeverity": "none",
        "maxScore": 0.0,
    }
    sev_order = {"none": 0, "warning": 1, "critical": 2}

    for feat in baseline.keys():
        feat_lower = feat.lower()
        # ✅ FIXED: Check against lowercase variant column references safely
        if feat_lower not in cur_df.columns:
            continue

        ref = np.array(baseline[feat])
        cur = cur_df[feat_lower].dropna().values

        if len(cur) < 10:
            continue

        psi_score = psi(ref, cur)
        ks_stat, ks_pvalue = ks_test(ref, cur)
        severity = classify_severity(psi_score, warning_threshold, critical_threshold)
        
        js_score = jensen_shannon_divergence(ref, cur)
        js_sev = js_severity(js_score)
        
        if sev_order[js_sev] > sev_order[severity]:
            severity = js_sev

        result["features"][feat] = {
            "psi": round(psi_score, 4),
            "ks_stat": round(ks_stat, 4),
            "ks_pvalue": round(ks_pvalue, 6),
            "js_div": round(js_score, 4),
            "severity": severity,
        }

        if sev_order[severity] > sev_order[result["maxSeverity"]]:
            result["maxSeverity"] = severity
            result["maxScore"] = psi_score

    result["triggerRetrain"] = result["maxSeverity"] == "critical"

    print("DRIFT_RESULT=" + json.dumps(result))

    print(f"\n=== Live DB Drift Report ===")
    print(f"Baseline: {baseline_path}")
    print(f"Datastore: PostgreSQL ({DB_HOST}) | Records analyzed: {len(cur_df)}")
    print(f"Max severity: {result['maxSeverity']}")
    print(f"Max score: {result['maxScore']:.4f}")
    print(f"Trigger retrain: {result['triggerRetrain']}")
    print(f"\nPer-feature Distribution Verification:")
    for feat, info in result["features"].items():
        print(f"  {feat}: PSI={info['psi']:.4f} KS={info['ks_stat']:.4f} p={info['ks_pvalue']:.4f} → {info['severity'].upper()}")

if __name__ == "__main__":
    main()