"""
5G RAN Log Generator — Creates realistic gNB/eNB log files.

Generates synthetic but realistic 5G RAN logs including:
- RRC connection setup/release events
- Handover events (intra/inter-frequency)
- RACH attempts and completions
- KPI measurements (RSRP, SINR, throughput, latency)
- Error events (RLF, S1/NG failures, cell degradation)
- Cell-level status messages
"""

import random
import datetime
import os
import yaml
import numpy as np


# Log message templates for different event types
LOG_TEMPLATES = {
    "rrc_setup": {
        "normal": [
            "RRC Connection Setup complete for UE {ue_id} on {cell_id} | RNTI={rnti} RSRP={rsrp}dBm SINR={sinr}dB",
            "RRC Setup Request from UE {ue_id} | cause=mo-Data {cell_id} RNTI={rnti}",
            "RRC Reconfiguration complete UE {ue_id} {cell_id} | bearer_id=1 RSRP={rsrp}dBm",
        ],
        "error": [
            "RRC Connection Setup FAILURE for UE {ue_id} on {cell_id} | cause=timer-expiry RSRP={rsrp}dBm SINR={sinr}dB",
            "RRC Connection Reject UE {ue_id} {cell_id} | cause=overload waitTime=4s",
            "RRC Re-establishment FAILURE UE {ue_id} {cell_id} | cause=reconfigFailure RSRP={rsrp}dBm",
        ],
    },
    "handover": {
        "normal": [
            "Handover SUCCESS UE {ue_id} | source={cell_id} target={target_cell} RSRP_src={rsrp}dBm RSRP_tgt={rsrp_tgt}dBm",
            "Measurement Report UE {ue_id} | event=A3 serving={cell_id} neighbor={target_cell} offset=3dB",
            "Handover Command sent UE {ue_id} | {cell_id} -> {target_cell} cause=betterSignal",
        ],
        "error": [
            "Handover FAILURE UE {ue_id} | source={cell_id} target={target_cell} cause=timer-T304-expiry RLF detected",
            "Too-Early Handover UE {ue_id} | {cell_id} -> {target_cell} timeInTarget=120ms",
            "Too-Late Handover UE {ue_id} | {cell_id} cause=RLF RSRP={rsrp}dBm pingpong=true",
        ],
    },
    "rach": {
        "normal": [
            "RACH Preamble received UE {ue_id} {cell_id} | preamble_id={preamble} TA={ta} power={rach_power}dBm",
            "RACH Procedure complete UE {ue_id} {cell_id} | attempts=1 delay={rach_delay}ms",
        ],
        "error": [
            "RACH FAILURE UE {ue_id} {cell_id} | max_retries_exceeded attempts=10 cause=no-response",
            "RACH Contention detected UE {ue_id} {cell_id} | preamble_id={preamble} collision=true",
        ],
    },
    "kpi": {
        "normal": [
            "KPI Report {cell_id} | DL_throughput={dl_tp}Mbps UL_throughput={ul_tp}Mbps active_UEs={active_ues} PRB_util={prb_util}%",
            "KPI Report {cell_id} | avg_latency={latency}ms jitter={jitter}ms packet_loss={pkt_loss}%",
            "KPI Report {cell_id} | RSRP_avg={rsrp}dBm SINR_avg={sinr}dB CQI_avg={cqi} BLER={bler}%",
        ],
        "error": [
            "KPI ALERT {cell_id} | DL_throughput={dl_tp}Mbps DEGRADED below threshold UL_throughput={ul_tp}Mbps PRB_util={prb_util}%",
            "KPI ALERT {cell_id} | avg_latency={latency}ms EXCEEDS SLA jitter={jitter}ms packet_loss={pkt_loss}%",
            "KPI ALERT {cell_id} | RSRP_avg={rsrp}dBm POOR COVERAGE SINR_avg={sinr}dB CQI_avg={cqi}",
        ],
    },
    "cell_status": {
        "normal": [
            "Cell {cell_id} STATUS=ACTIVE | connected_UEs={active_ues} DL_PRB_usage={prb_util}% temperature={temp}C",
            "Cell {cell_id} heartbeat OK | uptime={uptime}h load={load}%",
        ],
        "error": [
            "Cell {cell_id} STATUS=DEGRADED | alarm=HIGH_INTERFERENCE connected_UEs={active_ues} SINR_avg={sinr}dB",
            "Cell {cell_id} STATUS=DOWN | alarm=HARDWARE_FAULT last_heartbeat={uptime}s ago",
            "Cell {cell_id} OVERLOAD WARNING | connected_UEs={active_ues} PRB_util={prb_util}% admission_blocked=true",
        ],
    },
    "ngap": {
        "normal": [
            "NGAP InitialContextSetup SUCCESS UE {ue_id} | AMF={amf_id} gNB={gnb_id} 5QI=9 PDU_session=1",
            "NGAP UEContextRelease UE {ue_id} | cause=normal-release AMF={amf_id}",
        ],
        "error": [
            "NGAP InitialContextSetup FAILURE UE {ue_id} | AMF={amf_id} gNB={gnb_id} cause=radio-connection-with-ue-lost",
            "NGAP PathSwitch FAILURE UE {ue_id} | AMF={amf_id} cause=unknown-target-ID",
            "NGAP Connection LOST | AMF={amf_id} gNB={gnb_id} SCTP_assoc=DOWN retrying...",
        ],
    },
}

LOG_LEVELS = {
    "normal": ["INFO", "DEBUG", "INFO", "INFO"],
    "error": ["ERROR", "WARNING", "CRITICAL", "ERROR"],
}

MODULES = ["RRC", "HO", "RACH", "L1", "MAC", "RLC", "PDCP", "NGAP", "CELL_MGR", "KPI_MON"]


def generate_kpi_values(is_anomaly=False):
    """Generate realistic KPI values, with degraded values for anomalies."""
    if is_anomaly:
        return {
            "rsrp": random.randint(-130, -110),
            "sinr": round(random.uniform(-5, 3), 1),
            "rsrp_tgt": random.randint(-125, -100),
            "dl_tp": round(random.uniform(0.5, 15), 1),
            "ul_tp": round(random.uniform(0.1, 5), 1),
            "latency": round(random.uniform(30, 150), 1),
            "jitter": round(random.uniform(10, 50), 1),
            "pkt_loss": round(random.uniform(2, 15), 1),
            "prb_util": random.randint(85, 100),
            "active_ues": random.randint(80, 150),
            "cqi": random.randint(1, 5),
            "bler": round(random.uniform(5, 25), 1),
            "rach_power": random.randint(-110, -95),
            "rach_delay": random.randint(50, 200),
            "ta": random.randint(30, 63),
            "temp": random.randint(60, 85),
            "load": random.randint(85, 100),
            "uptime": random.randint(1, 100),
        }
    else:
        return {
            "rsrp": random.randint(-100, -60),
            "sinr": round(random.uniform(8, 25), 1),
            "rsrp_tgt": random.randint(-95, -55),
            "dl_tp": round(random.uniform(50, 500), 1),
            "ul_tp": round(random.uniform(10, 100), 1),
            "latency": round(random.uniform(2, 15), 1),
            "jitter": round(random.uniform(0.5, 5), 1),
            "pkt_loss": round(random.uniform(0, 0.5), 2),
            "prb_util": random.randint(20, 70),
            "active_ues": random.randint(5, 60),
            "cqi": random.randint(8, 15),
            "bler": round(random.uniform(0.1, 2), 1),
            "rach_power": random.randint(-80, -60),
            "rach_delay": random.randint(3, 20),
            "ta": random.randint(0, 15),
            "temp": random.randint(30, 50),
            "load": random.randint(10, 60),
            "uptime": random.randint(100, 10000),
        }


def generate_log_entry(timestamp, cell_ids, gnb_id, is_anomaly=False):
    """Generate a single log entry."""
    event_types = list(LOG_TEMPLATES.keys())
    # Anomalies more likely to be errors
    if is_anomaly:
        event_type = random.choice(event_types)
        severity = "error"
    else:
        event_type = random.choice(event_types)
        severity = random.choices(["normal", "error"], weights=[0.95, 0.05])[0]

    templates = LOG_TEMPLATES[event_type][severity]
    template = random.choice(templates)

    cell_id = random.choice(cell_ids)
    other_cells = [c for c in cell_ids if c != cell_id]
    target_cell = random.choice(other_cells) if other_cells else cell_id

    kpi = generate_kpi_values(is_anomaly)

    log_level = random.choice(LOG_LEVELS[severity])
    module = random.choice(MODULES)

    msg = template.format(
        ue_id=f"UE-{random.randint(1000, 9999)}",
        cell_id=cell_id,
        target_cell=target_cell,
        rnti=f"0x{random.randint(0x1000, 0xFFFF):04X}",
        preamble=random.randint(0, 63),
        amf_id=f"AMF-{random.randint(1, 3)}",
        gnb_id=gnb_id,
        **kpi,
    )

    ts_str = timestamp.strftime("%Y-%m-%d %H:%M:%S.") + f"{timestamp.microsecond // 1000:03d}"
    return f"{ts_str} [{log_level:8s}] [{module:8s}] {msg}"


def generate_logs(config_path="configs/default.yaml", output_path=None):
    """Generate a complete log file based on configuration."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    gen_cfg = config["log_generator"]
    num_entries = gen_cfg["num_entries"]
    cell_ids = gen_cfg["cell_ids"]
    anomaly_ratio = gen_cfg["anomaly_ratio"]
    duration_hours = gen_cfg["duration_hours"]
    gnb_id = gen_cfg["gnb_id"]

    if output_path is None:
        output_path = os.path.join("data", "sample_logs", "gnb_log.log")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Generate timestamps spread across duration
    start_time = datetime.datetime(2025, 6, 15, 0, 0, 0)
    total_seconds = duration_hours * 3600
    timestamps = sorted([
        start_time + datetime.timedelta(seconds=random.uniform(0, total_seconds))
        for _ in range(num_entries)
    ])

    # Decide which entries are anomalies
    num_anomalies = int(num_entries * anomaly_ratio)
    anomaly_indices = set(random.sample(range(num_entries), num_anomalies))

    # Generate anomaly bursts (clustered anomalies — more realistic)
    burst_centers = random.sample(range(200, num_entries - 200), num_anomalies // 5)
    for center in burst_centers:
        for offset in range(-10, 10):
            idx = center + offset
            if 0 <= idx < num_entries:
                anomaly_indices.add(idx)

    lines = []
    for i, ts in enumerate(timestamps):
        is_anomaly = i in anomaly_indices
        line = generate_log_entry(ts, cell_ids, gnb_id, is_anomaly)
        lines.append(line)

    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    actual_anomalies = len(anomaly_indices)
    print(f"  generated {num_entries} log entries ({actual_anomalies} anomalous, {actual_anomalies/num_entries*100:.1f}%)")
    print(f"  saved to: {output_path}")

    return output_path, anomaly_indices


if __name__ == "__main__":
    generate_logs()
