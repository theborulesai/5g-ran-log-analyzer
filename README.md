# 5G RAN Log Analyzer & Anomaly Detector

A Python-based CLI tool that parses gNB/eNB log files, extracts network KPI features, detects anomalies using 3 unsupervised ML algorithms, and auto-generates fault reports with visualizations.

## What It Does

- **Parses** realistic 5G RAN logs (RRC, Handover, RACH, KPI, NGAP, Cell Status events)
- **Extracts** 70+ engineered features (rolling stats, error rates, event frequencies, trends)
- **Detects anomalies** using Isolation Forest, Local Outlier Factor, and One-Class SVM
- **Combines** predictions via majority voting ensemble for robust detection
- **Generates** 8 analysis figures and an HTML fault report — all in a single command

## Project Structure

```
5g-ran-log-analyzer/
├── main.py                      # Run this — full pipeline in one command
├── configs/
│   └── default.yaml             # All configurable parameters
├── src/
│   ├── log_generator.py         # Generates realistic gNB/eNB log data
│   ├── log_parser.py            # Parses raw logs into structured DataFrame
│   ├── feature_extractor.py     # Engineers 70+ ML features
│   ├── anomaly_detector.py      # 3 ML algorithms + ensemble voting
│   ├── visualization.py         # Generates 8 analysis figures
│   └── report_generator.py      # HTML fault report builder
├── tests/
│   └── test_pipeline.py         # pytest test suite (13 tests)
├── data/sample_logs/            # Generated log files
├── results/                     # Output figures (8 PNGs)
├── reports/                     # HTML anomaly report
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python3 main.py
```

## Run Tests

```bash
python3 -m pytest tests/ -v
```

## 3 Anomaly Detection Algorithms

| Algorithm | Type | How It Works |
|-----------|------|-------------|
| Isolation Forest | Tree-based | Isolates anomalies via random splits — fewer splits = more anomalous |
| Local Outlier Factor | Density-based | Compares local density of a point to its neighbors |
| One-Class SVM | Kernel-based | Learns a boundary around normal data in high-dimensional space |

Results are combined via **majority voting** (2 out of 3 must agree) for robust detection.

## Output

- **8 figures** in `results/` (event distribution, severity, KPI time series, anomaly scores, timeline, cell heatmap, algorithm comparison, feature importance)
- **HTML report** in `reports/anomaly_report.html` with stats, affected cells, and sample anomalous log entries

## Tech Stack

Python, scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, PyYAML, Jinja2
