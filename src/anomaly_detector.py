"""
5G RAN Anomaly Detector — ML-based anomaly detection on log features.

Uses 3 unsupervised algorithms:
1. Isolation Forest — tree-based outlier detection
2. Local Outlier Factor (LOF) — density-based
3. One-Class SVM — kernel-based boundary learning

Combines predictions via majority voting for robust anomaly labeling.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


def get_feature_columns(df):
    """Get numeric feature columns suitable for ML."""
    exclude = {"line_num", "raw_message", "timestamp", "log_level", "module",
               "ue_id", "cell_id", "event_type", "severity", "is_error"}
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                    if c not in exclude]
    return feature_cols


def run_isolation_forest(X, config):
    """Run Isolation Forest anomaly detection."""
    clf = IsolationForest(
        n_estimators=config.get("n_estimators", 100),
        contamination=config.get("contamination", 0.08),
        random_state=config.get("random_state", 42),
        n_jobs=-1,
    )
    predictions = clf.fit_predict(X)  # 1 = normal, -1 = anomaly
    scores = clf.decision_function(X)
    return predictions, scores, clf


def run_local_outlier_factor(X, config):
    """Run Local Outlier Factor anomaly detection."""
    clf = LocalOutlierFactor(
        n_neighbors=config.get("n_neighbors", 20),
        contamination=config.get("contamination", 0.08),
        n_jobs=-1,
    )
    predictions = clf.fit_predict(X)
    scores = clf.negative_outlier_factor_
    return predictions, scores, clf


def run_one_class_svm(X, config):
    """Run One-Class SVM anomaly detection (on subsample for speed)."""
    max_samples = 5000
    if len(X) > max_samples:
        indices = np.random.choice(len(X), max_samples, replace=False)
        X_train = X[indices]
    else:
        X_train = X

    clf = OneClassSVM(
        kernel=config.get("kernel", "rbf"),
        nu=config.get("nu", 0.08),
    )
    clf.fit(X_train)
    predictions = clf.predict(X)
    scores = clf.decision_function(X)
    return predictions, scores, clf


def detect_anomalies(df, config):
    """
    Run all 3 anomaly detection algorithms and combine results.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-enriched log data.
    config : dict
        Anomaly detection configuration.

    Returns
    -------
    pd.DataFrame
        DataFrame with anomaly labels and scores added.
    dict
        Per-algorithm results and metadata.
    """
    feature_cols = get_feature_columns(df)
    print(f"  using {len(feature_cols)} features for anomaly detection")

    # Prepare feature matrix
    X_raw = df[feature_cols].fillna(0).values

    # Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    results = {}
    ad_config = config.get("anomaly_detection", {})

    # --- Isolation Forest ---
    print("  running Isolation Forest...")
    if_config = ad_config.get("isolation_forest", {})
    if_preds, if_scores, if_model = run_isolation_forest(X, if_config)
    df["if_prediction"] = if_preds
    df["if_score"] = if_scores
    n_if = (if_preds == -1).sum()
    results["isolation_forest"] = {
        "anomalies_detected": int(n_if),
        "percentage": round(n_if / len(df) * 100, 2),
        "model": if_model,
    }
    print(f"    → detected {n_if} anomalies ({n_if/len(df)*100:.1f}%)")

    # --- Local Outlier Factor ---
    print("  running Local Outlier Factor...")
    lof_config = ad_config.get("local_outlier_factor", {})
    lof_preds, lof_scores, lof_model = run_local_outlier_factor(X, lof_config)
    df["lof_prediction"] = lof_preds
    df["lof_score"] = lof_scores
    n_lof = (lof_preds == -1).sum()
    results["local_outlier_factor"] = {
        "anomalies_detected": int(n_lof),
        "percentage": round(n_lof / len(df) * 100, 2),
        "model": lof_model,
    }
    print(f"    → detected {n_lof} anomalies ({n_lof/len(df)*100:.1f}%)")

    # --- One-Class SVM ---
    print("  running One-Class SVM...")
    svm_config = ad_config.get("one_class_svm", {})
    svm_preds, svm_scores, svm_model = run_one_class_svm(X, svm_config)
    df["svm_prediction"] = svm_preds
    df["svm_score"] = svm_scores
    n_svm = (svm_preds == -1).sum()
    results["one_class_svm"] = {
        "anomalies_detected": int(n_svm),
        "percentage": round(n_svm / len(df) * 100, 2),
        "model": svm_model,
    }
    print(f"    → detected {n_svm} anomalies ({n_svm/len(df)*100:.1f}%)")

    # --- Majority Voting Ensemble ---
    votes = np.column_stack([if_preds, lof_preds, svm_preds])
    anomaly_votes = (votes == -1).sum(axis=1)
    df["anomaly_votes"] = anomaly_votes
    df["is_anomaly"] = (anomaly_votes >= 2).astype(int)  # majority: 2 out of 3

    n_ensemble = df["is_anomaly"].sum()
    results["ensemble"] = {
        "anomalies_detected": int(n_ensemble),
        "percentage": round(n_ensemble / len(df) * 100, 2),
        "method": "majority_voting (2/3)",
    }
    print(f"\n  Ensemble (majority voting): {n_ensemble} anomalies ({n_ensemble/len(df)*100:.1f}%)")

    results["scaler"] = scaler
    results["feature_columns"] = feature_cols

    return df, results


if __name__ == "__main__":
    import yaml
    from log_parser import parse_log_file
    from feature_extractor import build_feature_matrix

    with open("configs/default.yaml") as f:
        config = yaml.safe_load(f)

    df = parse_log_file("data/sample_logs/gnb_log.log")
    df = build_feature_matrix(df)
    df, results = detect_anomalies(df, config)

    for algo, info in results.items():
        if algo not in ("scaler", "feature_columns"):
            print(f"  {algo}: {info}")
