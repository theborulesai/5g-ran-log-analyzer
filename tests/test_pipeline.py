"""Tests for 5G RAN Log Analyzer pipeline."""

import os
import sys
import pytest
import pandas as pd
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from src.log_generator import generate_logs
from src.log_parser import parse_log_file, classify_event, classify_severity, is_error_event
from src.feature_extractor import build_feature_matrix
from src.anomaly_detector import detect_anomalies, get_feature_columns


CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")


@pytest.fixture(scope="module")
def sample_log():
    """Generate a small sample log for testing."""
    log_path = os.path.join(os.path.dirname(__file__), "..", "data", "test_logs", "test.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    # Generate small log
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)
    config["log_generator"]["num_entries"] = 500
    # Write temp config
    tmp_cfg = os.path.join(os.path.dirname(__file__), "test_config.yaml")
    with open(tmp_cfg, "w") as f:
        yaml.dump(config, f)
    generate_logs(tmp_cfg, output_path=log_path)
    yield log_path
    os.remove(tmp_cfg)


@pytest.fixture(scope="module")
def parsed_df(sample_log):
    return parse_log_file(sample_log)


@pytest.fixture(scope="module")
def featured_df(parsed_df):
    return build_feature_matrix(parsed_df, window=20)


class TestLogParser:
    def test_parse_returns_dataframe(self, parsed_df):
        assert isinstance(parsed_df, pd.DataFrame)
        assert len(parsed_df) == 500

    def test_required_columns(self, parsed_df):
        required = ["timestamp", "log_level", "module", "event_type", "severity", "is_error"]
        for col in required:
            assert col in parsed_df.columns, f"Missing column: {col}"

    def test_event_classification(self):
        assert classify_event("RRC Connection Setup complete") == "rrc_setup"
        assert classify_event("Handover SUCCESS UE") == "handover"
        assert classify_event("RACH Preamble received") == "rach"
        assert classify_event("KPI Report Cell-01") == "kpi_report"
        assert classify_event("NGAP InitialContextSetup") == "ngap"

    def test_severity_classification(self):
        assert classify_severity("FAILURE detected", "ERROR") == "error"
        assert classify_severity("Setup complete OK", "INFO") == "info"
        assert classify_severity("ALERT threshold exceeded", "WARNING") == "warning"

    def test_error_detection(self):
        assert is_error_event("RRC Connection Setup FAILURE") == 1
        assert is_error_event("RRC Connection Setup complete") == 0

    def test_timestamps_sorted(self, parsed_df):
        ts = parsed_df["timestamp"].dropna()
        assert ts.is_monotonic_increasing


class TestFeatureExtractor:
    def test_features_added(self, featured_df):
        assert "hour" in featured_df.columns
        assert "error_rate" in featured_df.columns
        assert "cell_code" in featured_df.columns

    def test_rolling_features_exist(self, featured_df):
        roll_cols = [c for c in featured_df.columns if "_roll_" in c]
        assert len(roll_cols) > 0, "No rolling features created"

    def test_no_inf_values(self, featured_df):
        numeric = featured_df.select_dtypes(include=[np.number])
        assert not np.isinf(numeric.values).any(), "Infinite values found"

    def test_feature_count(self, featured_df):
        feat_cols = get_feature_columns(featured_df)
        assert len(feat_cols) >= 30, f"Too few features: {len(feat_cols)}"


class TestAnomalyDetector:
    def test_detection_runs(self, featured_df):
        with open(CONFIG_PATH) as f:
            config = yaml.safe_load(f)
        df, results = detect_anomalies(featured_df, config)
        assert "is_anomaly" in df.columns
        assert "isolation_forest" in results
        assert "local_outlier_factor" in results
        assert "one_class_svm" in results
        assert "ensemble" in results

    def test_anomaly_binary(self, featured_df):
        with open(CONFIG_PATH) as f:
            config = yaml.safe_load(f)
        df, _ = detect_anomalies(featured_df, config)
        assert set(df["is_anomaly"].unique()).issubset({0, 1})

    def test_anomaly_rate_reasonable(self, featured_df):
        with open(CONFIG_PATH) as f:
            config = yaml.safe_load(f)
        df, _ = detect_anomalies(featured_df, config)
        rate = df["is_anomaly"].mean()
        assert 0.01 < rate < 0.5, f"Anomaly rate {rate:.2%} seems unreasonable"
