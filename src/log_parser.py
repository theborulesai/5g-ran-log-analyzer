"""
5G RAN Log Parser — Parses gNB/eNB log files into structured DataFrames.

Extracts structured fields from raw log text:
- Timestamp, log level, module
- Event type classification (RRC, Handover, RACH, KPI, NGAP, Cell Status)
- KPI values (RSRP, SINR, throughput, latency, etc.)
- UE identifiers, cell IDs
- Error/failure indicators
"""

import re
import pandas as pd
import numpy as np


# Regex patterns for field extraction
PATTERNS = {
    "timestamp": re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})"),
    "log_level": re.compile(r"\[(\w+)\s*\]"),
    "module": re.compile(r"\]\s*\[(\w+)\s*\]"),
    "ue_id": re.compile(r"UE[- ](\d+)"),
    "cell_id": re.compile(r"(Cell-\d+)"),
    "rsrp": re.compile(r"RSRP[_a-z]*=(-?\d+)"),
    "sinr": re.compile(r"SINR[_a-z]*=(-?[\d.]+)"),
    "dl_throughput": re.compile(r"DL_throughput=([\d.]+)"),
    "ul_throughput": re.compile(r"UL_throughput=([\d.]+)"),
    "latency": re.compile(r"latency=([\d.]+)"),
    "jitter": re.compile(r"jitter=([\d.]+)"),
    "packet_loss": re.compile(r"packet_loss=([\d.]+)"),
    "prb_util": re.compile(r"PRB_util=(\d+)"),
    "active_ues": re.compile(r"(?:active_UEs|connected_UEs)=(\d+)"),
    "cqi": re.compile(r"CQI[_a-z]*=(\d+)"),
    "bler": re.compile(r"BLER=([\d.]+)"),
    "rnti": re.compile(r"RNTI=(0x[0-9A-Fa-f]+)"),
}

# Event type classification keywords
EVENT_KEYWORDS = {
    "rrc_setup": ["RRC Connection Setup", "RRC Setup", "RRC Reconfiguration", "RRC Re-establishment"],
    "rrc_release": ["RRC Connection Release", "UEContextRelease"],
    "handover": ["Handover", "Measurement Report", "Too-Early", "Too-Late"],
    "rach": ["RACH"],
    "kpi_report": ["KPI Report", "KPI ALERT"],
    "cell_status": ["Cell.*STATUS", "heartbeat", "OVERLOAD"],
    "ngap": ["NGAP"],
}

# Severity classification
SEVERITY_KEYWORDS = {
    "critical": ["CRITICAL", "DOWN", "LOST", "FAILURE.*max_retries"],
    "error": ["ERROR", "FAILURE", "FAULT", "REJECT"],
    "warning": ["WARNING", "ALERT", "DEGRADED", "OVERLOAD", "Too-Early", "Too-Late"],
    "info": ["INFO", "DEBUG", "SUCCESS", "complete", "OK"],
}


def classify_event(message):
    """Classify log message into event type."""
    for event_type, keywords in EVENT_KEYWORDS.items():
        for kw in keywords:
            if re.search(kw, message, re.IGNORECASE):
                return event_type
    return "other"


def classify_severity(message, log_level):
    """Classify severity based on message content and log level."""
    for severity, keywords in SEVERITY_KEYWORDS.items():
        for kw in keywords:
            if re.search(kw, message, re.IGNORECASE):
                return severity
    return "info"


def is_error_event(message):
    """Check if the message indicates an error/failure."""
    error_indicators = ["FAILURE", "ERROR", "FAULT", "REJECT", "LOST", "DOWN",
                        "DEGRADED", "ALERT", "OVERLOAD", "collision", "expiry"]
    return int(any(kw in message.upper() for kw in [k.upper() for k in error_indicators]))


def extract_field(pattern, text, cast=None, default=None):
    """Extract a field from text using regex pattern."""
    match = pattern.search(text)
    if match:
        value = match.group(1)
        if cast:
            try:
                return cast(value)
            except (ValueError, TypeError):
                return default
        return value
    return default


def parse_log_file(log_path):
    """
    Parse a gNB/eNB log file into a structured pandas DataFrame.

    Parameters
    ----------
    log_path : str
        Path to the log file.

    Returns
    -------
    pd.DataFrame
        Structured log data with extracted fields.
    """
    records = []

    with open(log_path, "r") as f:
        lines = f.readlines()

    for line_num, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue

        record = {
            "line_num": line_num,
            "raw_message": line,
            "timestamp": extract_field(PATTERNS["timestamp"], line),
            "log_level": extract_field(PATTERNS["log_level"], line, default="UNKNOWN"),
            "module": extract_field(PATTERNS["module"], line, default="UNKNOWN"),
            "ue_id": extract_field(PATTERNS["ue_id"], line),
            "cell_id": extract_field(PATTERNS["cell_id"], line),
            "rsrp": extract_field(PATTERNS["rsrp"], line, cast=float),
            "sinr": extract_field(PATTERNS["sinr"], line, cast=float),
            "dl_throughput": extract_field(PATTERNS["dl_throughput"], line, cast=float),
            "ul_throughput": extract_field(PATTERNS["ul_throughput"], line, cast=float),
            "latency": extract_field(PATTERNS["latency"], line, cast=float),
            "jitter": extract_field(PATTERNS["jitter"], line, cast=float),
            "packet_loss": extract_field(PATTERNS["packet_loss"], line, cast=float),
            "prb_util": extract_field(PATTERNS["prb_util"], line, cast=float),
            "active_ues": extract_field(PATTERNS["active_ues"], line, cast=int),
            "cqi": extract_field(PATTERNS["cqi"], line, cast=int),
            "bler": extract_field(PATTERNS["bler"], line, cast=float),
        }

        record["event_type"] = classify_event(line)
        record["severity"] = classify_severity(line, record["log_level"])
        record["is_error"] = is_error_event(line)

        records.append(record)

    df = pd.DataFrame(records)

    # Parse timestamps
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")

    # Sort by timestamp
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"  parsed {len(df)} log entries from {log_path}")
    print(f"  event types: {df['event_type'].value_counts().to_dict()}")
    print(f"  error entries: {df['is_error'].sum()} ({df['is_error'].mean()*100:.1f}%)")

    return df


if __name__ == "__main__":
    df = parse_log_file("data/sample_logs/gnb_log.log")
    print(f"\nDataFrame shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
