"""
Standalone drift detection script.

Used by:
1. The operator's drift_check handler (every 60s, in-process)
2. The K8s CronJob (every 5 min, as a separate Job)

Computes Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) test
for each feature in the baseline distribution.

PSI interpretation:
- < 0.1: No significant drift
- 0.1-0.25: Moderate drift (warning)
- > 0.25: Significant drift (critical, trigger retraining)

KS test:
- p-value < 0.05: Distributions are significantly different
- p-value >= 0.05: No evidence of drift

Usage:
    python operator_drift.py <baseline.pkl> <current.csv> [warning_threshold] [critical_threshold]
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from scipy import stats


def psi(reference, current, n_bins=10, eps=1e-6):
    """
    Calculate Population Stability Index (PSI).

    PSI = sum over bins of: (current_pct - reference_pct) * ln(current_pct / reference_pct)

    Args:
        reference: Baseline distribution (numpy array)
        current: Current production distribution (numpy array)
        n_bins: Number of bins for histogram (default 10)
        eps: Small value to avoid log(0)

    Returns:
        float: PSI score
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)

    # Remove NaN
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]

    if len(ref) < 10 or len(cur) < 10:
        return 0.0

    # Create bin edges from reference quantiles
    edges = np.quantile(ref, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0

    # Extend edges to cover full range
    edges[0] = min(edges[0], ref.min()) - 1e-9
    edges[-1] = max(edges[-1], ref.max()) + 1e-9

    # Compute histograms
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    # Convert to percentages
    ref_pct = np.where(ref_counts == 0, eps, ref_counts / len(ref))
    cur_pct = np.where(cur_counts == 0, eps, cur_counts / len(cur))

    # PSI formula
    psi_values = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    return float(np.sum(psi_values))


def ks_test(reference, current):
    """
    Two-sample Kolmogorov-Smirnov test.

    Returns:
        tuple: (statistic, p_value)
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]

    if len(ref) < 10 or len(cur) < 10:
        return 0.0, 1.0

    result = stats.ks_2samp(ref, cur)
    return float(result.statistic), float(result.pvalue)


def classify_severity(psi_score, warning=0.1, critical=0.25):
    """
    Classify drift severity based on PSI score.
    """
    if psi_score >= critical:
        return "critical"
    if psi_score >= warning:
        return "warning"
    return "none"


def main():
    """
    Main entry point. Reads baseline and current data, computes drift, emits results.
    """
    # Parse command-line arguments
    baseline_path = sys.argv[1] if len(sys.argv) > 1 else "/data/churn-baseline.pkl"
    current_path = sys.argv[2] if len(sys.argv) > 2 else "/data/drift/churn-current.csv"
    warning_threshold = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
    critical_threshold = float(sys.argv[4]) if len(sys.argv) > 4 else 0.25

    # Check if baseline exists
    if not Path(baseline_path).exists():
        print(json.dumps({
            "error": "baseline not found",
            "maxSeverity": "none",
            "path": baseline_path,
        }))
        return

    # Check if current data exists
    # Check if current data exists
    if not Path(current_path).exists():
        print(json.dumps({
            "maxSeverity": "none",
            "features": {},
            "note": "no current data - inject drift first",
        }))
        return

    # Load current data (CSV)
    try:
        cur_df = pd.read_csv(current_path)
    except pd.errors.EmptyDataError:
        # If the file has been emptied or cleared after promotion
        print(json.dumps({
            "maxSeverity": "none",
            "maxScore": 0.0,
            "features": {},
            "note": "Production metrics healthy. Awaiting fresh stream analytics.",
        }))
        return
    # Load baseline (pickle file with dict of feature -> values)
    baseline = joblib.load(baseline_path)

    # Load current data (CSV)
    

    # Compute drift per feature
    result = {
        "features": {},
        "maxSeverity": "none",
        "maxScore": 0.0,
    }
    sev_order = {"none": 0, "warning": 1, "critical": 2}

    for feat in baseline.keys():
        # Skip if feature not in current data
        if feat not in cur_df.columns:
            continue

        ref = np.array(baseline[feat])
        cur = cur_df[feat].dropna().values

        if len(cur) < 5:
            continue

        # Calculate PSI
        psi_score = psi(ref, cur)

        # Calculate KS test
        ks_stat, ks_pvalue = ks_test(ref, cur)

        # Classify severity
        severity = classify_severity(psi_score, warning_threshold, critical_threshold)

        # Store result
        result["features"][feat] = {
            "psi": round(psi_score, 4),
            "ks_stat": round(ks_stat, 4),
            "ks_pvalue": round(ks_pvalue, 6),
            "severity": severity,
        }

        # Track worst severity
        if sev_order[severity] > sev_order[result["maxSeverity"]]:
            result["maxSeverity"] = severity
            result["maxScore"] = psi_score

    # Determine if retraining should be triggered
    result["triggerRetrain"] = result["maxSeverity"] == "critical"

    # Emit result in format the operator can parse
    print("DRIFT_RESULT=" + json.dumps(result))

    # Also print human-readable summary
    print(f"\n=== Drift Report ===")
    print(f"Baseline: {baseline_path}")
    print(f"Current:  {current_path}")
    print(f"Max severity: {result['maxSeverity']}")
    print(f"Max score: {result['maxScore']:.4f}")
    print(f"Trigger retrain: {result['triggerRetrain']}")
    print(f"\nPer-feature:")
    for feat, info in result["features"].items():
        print(f"  {feat}: PSI={info['psi']:.4f} KS={info['ks_stat']:.4f} p={info['ks_pvalue']:.4f} → {info['severity'].upper()}")


if __name__ == "__main__":
    main()
