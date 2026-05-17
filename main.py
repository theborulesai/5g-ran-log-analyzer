"""
5G RAN Log Analyzer — Main Pipeline
Runs all stages: log generation → parsing → feature extraction → anomaly detection → visualization → report
"""

import os
import sys
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.log_generator import generate_logs
from src.log_parser import parse_log_file
from src.feature_extractor import build_feature_matrix
from src.anomaly_detector import detect_anomalies
from src.visualization import generate_all_figures
from src.report_generator import generate_report


def main(config_path="configs/default.yaml"):
    print("=" * 60)
    print("  5G RAN Log Analyzer & Anomaly Detector")
    print("  Algorithms: Isolation Forest, LOF, One-Class SVM")
    print("  Output: 8 figures + HTML anomaly report")
    print("=" * 60)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Stage 1: Generate logs
    print("\n[1/5] Generating 5G RAN log data...")
    log_path, _ = generate_logs(config_path)

    # Stage 2: Parse logs
    print("\n[2/5] Parsing log file...")
    df = parse_log_file(log_path)

    # Stage 3: Feature extraction
    print("\n[3/5] Extracting features...")
    window = config.get("features", {}).get("window_size", 50)
    df = build_feature_matrix(df, window=window)

    # Stage 4: Anomaly detection
    print("\n[4/5] Running anomaly detection (3 algorithms)...")
    df, results = detect_anomalies(df, config)

    # Stage 5: Visualization + Report
    print("\n[5/5] Generating figures and report...")
    results_dir = config.get("results", {}).get("output_dir", "results")
    report_dir = config.get("report", {}).get("output_dir", "reports")
    generate_all_figures(df, results, output_dir=results_dir)
    generate_report(df, results, output_dir=report_dir)

    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print(f"  Log entries: {len(df)}")
    print(f"  Features: {len([c for c in df.columns if c not in {'line_num','raw_message','timestamp','log_level','module','ue_id','cell_id','event_type','severity'}])}")
    print(f"  Anomalies: {df['is_anomaly'].sum()} ({df['is_anomaly'].mean()*100:.1f}%)")
    print(f"  Figures: {results_dir}/")
    print(f"  Report: {report_dir}/anomaly_report.html")
    print("=" * 60)


if __name__ == "__main__":
    main()
