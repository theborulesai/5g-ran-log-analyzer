"""
5G RAN Feature Extractor — Engineers features from parsed log data.

Creates features for anomaly detection:
- Time-based features (hour, minute, time bucket)
- Rolling window statistics (mean, std, min, max) for KPIs
- Error rate metrics (per cell, per time bucket)
- Event frequency features
- Rate of change / trend features
"""

import pandas as pd
import numpy as np


def extract_time_features(df):
    """Extract time-based features from timestamps."""
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["minute"] = df["timestamp"].dt.minute
    df["second"] = df["timestamp"].dt.second
    df["time_bucket"] = (df["hour"] * 60 + df["minute"]) // 5  # 5-min buckets
    df["elapsed_sec"] = (df["timestamp"] - df["timestamp"].min()).dt.total_seconds()

    # Inter-arrival time between consecutive log entries
    df["inter_arrival_ms"] = df["timestamp"].diff().dt.total_seconds() * 1000
    df["inter_arrival_ms"] = df["inter_arrival_ms"].fillna(0)

    return df


def extract_rolling_features(df, window=50):
    """Compute rolling window statistics for numeric KPI columns."""
    kpi_cols = ["rsrp", "sinr", "dl_throughput", "ul_throughput",
                "latency", "jitter", "packet_loss", "prb_util",
                "active_ues", "cqi", "bler"]

    existing_cols = [c for c in kpi_cols if c in df.columns]
    df = df.copy()

    for col in existing_cols:
        series = df[col].ffill().fillna(0)
        df[f"{col}_roll_mean"] = series.rolling(window, min_periods=1).mean()
        df[f"{col}_roll_std"] = series.rolling(window, min_periods=1).std().fillna(0)
        df[f"{col}_roll_min"] = series.rolling(window, min_periods=1).min()
        df[f"{col}_roll_max"] = series.rolling(window, min_periods=1).max()

    return df


def extract_error_rate_features(df, window=100):
    """Compute error rate features using rolling windows."""
    df = df.copy()

    # Rolling error rate
    df["error_rate"] = df["is_error"].rolling(window, min_periods=1).mean()

    # Error burst detection: count errors in last N entries
    df["error_count_last50"] = df["is_error"].rolling(50, min_periods=1).sum()
    df["error_count_last20"] = df["is_error"].rolling(20, min_periods=1).sum()

    # Severity encoding
    severity_map = {"info": 0, "warning": 1, "error": 2, "critical": 3}
    df["severity_code"] = df["severity"].map(severity_map).fillna(0)
    df["severity_rolling_mean"] = df["severity_code"].rolling(window, min_periods=1).mean()

    return df


def extract_event_frequency_features(df, window=100):
    """Compute event type frequency features."""
    df = df.copy()

    # One-hot encode event types
    event_dummies = pd.get_dummies(df["event_type"], prefix="evt")
    for col in event_dummies.columns:
        df[f"{col}_freq"] = event_dummies[col].rolling(window, min_periods=1).mean()

    return df


def extract_trend_features(df):
    """Compute rate-of-change features for key KPIs."""
    kpi_cols = ["rsrp", "sinr", "dl_throughput", "latency", "prb_util", "active_ues"]
    existing_cols = [c for c in kpi_cols if c in df.columns]
    df = df.copy()

    for col in existing_cols:
        series = df[col].ffill().fillna(0)
        df[f"{col}_diff"] = series.diff().fillna(0)
        df[f"{col}_pct_change"] = series.pct_change().replace([np.inf, -np.inf], 0).fillna(0)

    return df


def extract_cell_features(df):
    """Extract per-cell aggregated features."""
    df = df.copy()

    # Encode cell_id as numeric
    if "cell_id" in df.columns:
        cell_map = {cell: i for i, cell in enumerate(df["cell_id"].dropna().unique())}
        df["cell_code"] = df["cell_id"].map(cell_map).fillna(-1).astype(int)
    else:
        df["cell_code"] = 0

    # Module encoding
    if "module" in df.columns:
        module_map = {mod: i for i, mod in enumerate(df["module"].dropna().unique())}
        df["module_code"] = df["module"].map(module_map).fillna(-1).astype(int)
    else:
        df["module_code"] = 0

    return df


def build_feature_matrix(df, window=50):
    """
    Build the complete feature matrix from parsed log DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Parsed log data from log_parser.
    window : int
        Rolling window size for feature computation.

    Returns
    -------
    pd.DataFrame
        Feature-enriched DataFrame ready for anomaly detection.
    """
    print("  extracting time features...")
    df = extract_time_features(df)

    print("  extracting rolling KPI features...")
    df = extract_rolling_features(df, window=window)

    print("  extracting error rate features...")
    df = extract_error_rate_features(df, window=window)

    print("  extracting event frequency features...")
    df = extract_event_frequency_features(df, window=window)

    print("  extracting trend features...")
    df = extract_trend_features(df)

    print("  extracting cell features...")
    df = extract_cell_features(df)

    # Count total features
    exclude = {"line_num", "raw_message", "timestamp", "log_level", "module",
               "ue_id", "cell_id", "event_type", "severity"}
    feature_cols = [c for c in df.columns if c not in exclude]
    print(f"  total features: {len(feature_cols)}")

    return df


if __name__ == "__main__":
    from log_parser import parse_log_file

    df = parse_log_file("data/sample_logs/gnb_log.log")
    df = build_feature_matrix(df)
    print(f"\nFinal shape: {df.shape}")
    print(f"Feature columns: {len([c for c in df.columns if c not in {'line_num', 'raw_message', 'timestamp', 'log_level', 'module', 'ue_id', 'cell_id', 'event_type', 'severity'}])}")
