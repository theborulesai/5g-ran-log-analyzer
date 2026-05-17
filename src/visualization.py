"""
5G RAN Visualization — Generates 8 analysis figures.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os


def setup_style():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"figure.figsize": (12, 6), "font.size": 11})


def plot_event_distribution(df, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    event_counts = df["event_type"].value_counts()
    axes[0].bar(event_counts.index, event_counts.values, color=sns.color_palette("Set2", len(event_counts)))
    axes[0].set_title("Log Event Type Distribution"); axes[0].tick_params(axis="x", rotation=45)
    module_counts = df["module"].value_counts().head(10)
    axes[1].barh(module_counts.index, module_counts.values, color=sns.color_palette("Set3", len(module_counts)))
    axes[1].set_title("Log Module Distribution")
    plt.tight_layout(); plt.savefig(os.path.join(output_dir, "fig1_event_distribution.png"), dpi=150); plt.close()
    print(f"  saved: fig1_event_distribution.png")


def plot_severity_distribution(df, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sev_counts = df["severity"].value_counts()
    colors_map = {"info": "#2ecc71", "warning": "#f39c12", "error": "#e74c3c", "critical": "#8e44ad"}
    axes[0].pie(sev_counts.values, labels=sev_counts.index, colors=[colors_map.get(s, "#95a5a6") for s in sev_counts.index], autopct="%1.1f%%")
    axes[0].set_title("Severity Distribution")
    if "time_bucket" in df.columns:
        err_rate = df.groupby("time_bucket")["is_error"].mean() * 100
        axes[1].plot(err_rate.index, err_rate.values, color="#e74c3c", linewidth=1.5)
        axes[1].fill_between(err_rate.index, err_rate.values, alpha=0.3, color="#e74c3c")
        axes[1].set_title("Error Rate Over Time"); axes[1].set_ylabel("Error Rate (%)")
    plt.tight_layout(); plt.savefig(os.path.join(output_dir, "fig2_severity_distribution.png"), dpi=150); plt.close()
    print(f"  saved: fig2_severity_distribution.png")


def plot_kpi_timeseries(df, output_dir):
    kpis = [k for k in ["rsrp", "sinr", "dl_throughput", "latency"] if k in df.columns and df[k].notna().sum() > 0]
    if not kpis: return
    fig, axes = plt.subplots(len(kpis), 1, figsize=(14, 3*len(kpis)), sharex=True)
    if len(kpis) == 1: axes = [axes]
    for i, kpi in enumerate(kpis):
        data = df[kpi].dropna()
        axes[i].plot(data.index[:2000], data.values[:2000], linewidth=0.8, alpha=0.8)
        if f"{kpi}_roll_mean" in df.columns:
            roll = df[f"{kpi}_roll_mean"].dropna()
            axes[i].plot(roll.index[:2000], roll.values[:2000], color="black", linewidth=1.5, label="Rolling Mean")
        axes[i].set_ylabel(kpi.upper()); axes[i].legend(loc="upper right", fontsize=9)
    axes[0].set_title("KPI Time Series (first 2000 entries)")
    plt.tight_layout(); plt.savefig(os.path.join(output_dir, "fig3_kpi_timeseries.png"), dpi=150); plt.close()
    print(f"  saved: fig3_kpi_timeseries.png")


def plot_anomaly_scores(df, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i, (col, title) in enumerate([("if_score", "Isolation Forest"), ("lof_score", "LOF"), ("svm_score", "One-Class SVM")]):
        if col in df.columns:
            axes[i].hist(df[df["is_anomaly"]==0][col], bins=50, alpha=0.6, color="#2ecc71", label="Normal", density=True)
            axes[i].hist(df[df["is_anomaly"]==1][col], bins=50, alpha=0.6, color="#e74c3c", label="Anomaly", density=True)
            axes[i].set_title(f"{title} Scores"); axes[i].legend()
    plt.tight_layout(); plt.savefig(os.path.join(output_dir, "fig4_anomaly_scores.png"), dpi=150); plt.close()
    print(f"  saved: fig4_anomaly_scores.png")


def plot_anomaly_timeline(df, output_dir):
    fig, ax = plt.subplots(figsize=(14, 5))
    if "time_bucket" in df.columns:
        anom = df.groupby("time_bucket")["is_anomaly"].sum()
        total = df.groupby("time_bucket").size()
        ax.bar(anom.index, anom.values, color="#e74c3c", alpha=0.7, label="Anomaly Count")
        ax2 = ax.twinx()
        ax2.plot(anom.index, (anom/total*100).fillna(0), color="#3498db", linewidth=2, label="Rate %")
        ax.set_title("Anomaly Detection Timeline"); ax.set_ylabel("Count"); ax2.set_ylabel("Rate %")
        ax.legend(loc="upper left"); ax2.legend(loc="upper right")
    plt.tight_layout(); plt.savefig(os.path.join(output_dir, "fig5_anomaly_timeline.png"), dpi=150); plt.close()
    print(f"  saved: fig5_anomaly_timeline.png")


def plot_cell_anomaly_heatmap(df, output_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    if "cell_id" in df.columns:
        pivot = df[df["is_anomaly"]==1].groupby(["cell_id", "event_type"]).size().unstack(fill_value=0)
        if not pivot.empty: sns.heatmap(pivot, annot=True, fmt="d", cmap="YlOrRd", ax=ax, linewidths=0.5)
        ax.set_title("Anomalies by Cell × Event Type")
    plt.tight_layout(); plt.savefig(os.path.join(output_dir, "fig6_cell_anomaly_heatmap.png"), dpi=150); plt.close()
    print(f"  saved: fig6_cell_anomaly_heatmap.png")


def plot_algorithm_comparison(results, output_dir):
    fig, ax = plt.subplots(figsize=(10, 5))
    algos = ["isolation_forest", "local_outlier_factor", "one_class_svm", "ensemble"]
    labels = ["Isolation Forest", "LOF", "One-Class SVM", "Ensemble (2/3)"]
    counts = [results[a]["anomalies_detected"] for a in algos if a in results]
    pcts = [results[a]["percentage"] for a in algos if a in results]
    bars = ax.bar(labels[:len(counts)], counts, color=["#3498db", "#2ecc71", "#e74c3c", "#f39c12"][:len(counts)])
    for bar, pct in zip(bars, pcts):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5, f"{pct}%", ha="center", fontweight="bold")
    ax.set_title("Algorithm Comparison"); ax.set_ylabel("Anomalies Detected")
    plt.tight_layout(); plt.savefig(os.path.join(output_dir, "fig7_algorithm_comparison.png"), dpi=150); plt.close()
    print(f"  saved: fig7_algorithm_comparison.png")


def plot_feature_importance(results, output_dir):
    fig, ax = plt.subplots(figsize=(10, 8))
    if "isolation_forest" in results:
        model = results["isolation_forest"].get("model")
        feat_cols = results.get("feature_columns", [])
        if model and hasattr(model, "feature_importances_") and feat_cols:
            imp = model.feature_importances_
            idx = np.argsort(imp)[-20:]
            ax.barh(range(len(idx)), imp[idx], color="#3498db")
            ax.set_yticks(range(len(idx))); ax.set_yticklabels([feat_cols[i] for i in idx])
            ax.set_title("Top 20 Features — Isolation Forest"); ax.set_xlabel("Importance")
    plt.tight_layout(); plt.savefig(os.path.join(output_dir, "fig8_feature_importance.png"), dpi=150); plt.close()
    print(f"  saved: fig8_feature_importance.png")


def generate_all_figures(df, results, output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    setup_style()
    plot_event_distribution(df, output_dir)
    plot_severity_distribution(df, output_dir)
    plot_kpi_timeseries(df, output_dir)
    plot_anomaly_scores(df, output_dir)
    plot_anomaly_timeline(df, output_dir)
    plot_cell_anomaly_heatmap(df, output_dir)
    plot_algorithm_comparison(results, output_dir)
    plot_feature_importance(results, output_dir)
    print(f"\n  all 8 figures saved to {output_dir}/")
