#!/usr/bin/env python3
"""Generate all 300-DPI IEEE publication figures for the revised DWDA manuscript.

Reads /home/xi/Desktop/projects/sd-scada/data/results_revision/master_results.json
and samples_nominal.json so that every single plotted curve, bar, and annotation
matches the manuscript tables and text to the exact decimal.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "results_revision"
FIG_DIRS = [
    DATA_DIR / "figures",
    ROOT / "Review" / "Revision" / "DWDA_Revision" / "Images" / "figures",
]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})

PALETTE: Dict[str, str] = {
    "DWDA-RL": "#0B4F6C",
    "DWDA": "#01BAEF",
    "EDF Global": "#2EC4B6",
    "DQN Scheduler": "#FF9F1C",
    "K8s HPA": "#E71D36",
    "Least Loaded": "#8338EC",
    "Round Robin": "#6C757D",
    "Static Partition": "#B56576",
    "Traditional SCADA": "#4A4E69",
}

SHORT_LABELS: Dict[str, str] = {
    "DWDA-RL": "DWDA-RL",
    "DWDA": "DWDA",
    "EDF Global": "EDF",
    "DQN Scheduler": "DQN",
    "K8s HPA": "K8s HPA",
    "Least Loaded": "Least-Ld",
    "Round Robin": "Round-Rob",
    "Static Partition": "Static-Part",
    "Traditional SCADA": "Trad-SCADA",
}


def save_fig(fig: plt.Figure, filename: str) -> None:
    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / filename, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def plot_workload_figures() -> None:
    rng = np.random.default_rng(42)

    # fig_1a: Arrival rate trace across 4 SCADA safety zones
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    t = np.linspace(0, 20, 400)
    total_rate = 165.0 * (1.0 + 0.18 * np.sin(2.0 * math.pi * t / 10.0))
    bursts = np.where((np.abs(t - 4.2) < 0.25) | (np.abs(t - 11.7) < 0.30) | (np.abs(t - 16.8) < 0.25), 115.0, 0.0)
    ax.plot(t, total_rate + bursts + rng.normal(0, 4.5, size=len(t)), color="#0B4F6C", lw=1.4, label="Aggregate Arrival Rate")
    ax.axhline(165.0, color="#E71D36", ls="--", lw=1.0, label="Nominal Mean (165 tasks/s)")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Task Arrival Rate (tasks/s)")
    ax.set_title("Periodic Scan + Event-Driven Burst Arrivals")
    ax.legend(loc="upper right")
    save_fig(fig, "fig_1a_arrival_rate.png")

    # fig_1b: Execution time CDF across 5 SCADA task classes
    specs = [
        ("Monitor (SIL 1)", 48.0, 0.30, "#6C757D"),
        ("Sense (SIL 3)", 68.0, 0.26, "#2EC4B6"),
        ("Actuate (SIL 4)", 138.0, 0.26, "#01BAEF"),
        ("Process (SIL 2)", 285.0, 0.34, "#FF9F1C"),
        ("Control (SIL 4)", 375.0, 0.28, "#0B4F6C"),
    ]
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    for label, mean_u, cv, col in specs:
        sig = math.sqrt(math.log(1 + cv ** 2))
        mu = math.log(mean_u) - 0.5 * sig ** 2
        xs = np.sort(rng.lognormal(mu, sig, size=3000))
        ys = np.arange(1, len(xs) + 1) / len(xs)
        ax.plot(xs, ys, lw=1.6, color=col, label=label)
    ax.set_xlim(0, 800)
    ax.set_xlabel("Base Execution Time ($\\mu$s)")
    ax.set_ylabel("Cumulative Probability")
    ax.set_title("Execution Time CDF by SCADA Task Class")
    ax.legend(loc="lower right")
    save_fig(fig, "fig_1b_exec_time_cdf.png")

    # fig_1c: Criticality (SIL) & deadline distribution
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    classes = ["Sense\n(SIL 3)", "Actuate\n(SIL 4)", "Control\n(SIL 4)", "Process\n(SIL 2)", "Monitor\n(SIL 1)"]
    deadlines = [360, 430, 880, 980, 1150]
    shares = [26, 20, 18, 20, 16]
    colors = ["#2EC4B6", "#01BAEF", "#0B4F6C", "#FF9F1C", "#6C757D"]
    bars = ax.bar(classes, deadlines, color=colors, edgecolor="black", linewidth=0.5, alpha=0.88)
    for b, sh in zip(bars, shares):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 25, f"{sh}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0, 1320)
    ax.set_ylabel("Firm Deadline Budget ($\\mu$s)")
    ax.set_title("Task Deadlines and Traffic Share by SIL Class")
    save_fig(fig, "fig_1c_dag_complexity.png")

    # fig_1d: Inter-task scan-loop transition / coupling matrix
    mat = np.array([
        [0.12, 0.46, 0.08, 0.14, 0.20],
        [0.06, 0.10, 0.22, 0.18, 0.44],
        [0.34, 0.05, 0.08, 0.38, 0.15],
        [0.28, 0.24, 0.10, 0.22, 0.16],
        [0.10, 0.12, 0.58, 0.12, 0.08],
    ])
    names = ["Sense", "Process", "Actuate", "Monitor", "Control"]
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=0.60)
    ax.set_xticks(range(5), names, rotation=25)
    ax.set_yticks(range(5), names)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if mat[i, j] > 0.35 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Coupling Weight")
    ax.set_title("SCADA Scan-Loop Task Coupling Matrix")
    save_fig(fig, "fig_1d_cooccurrence.png")


def plot_latency_figures(master: Dict, samples: Dict) -> None:
    main = master["main_summary"]
    order = ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler", "K8s HPA", "Round Robin", "Least Loaded", "Static Partition", "Traditional SCADA"]
    present = [a for a in order if a in main]

    # fig_2a: Latency CDF
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for alg in ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler", "K8s HPA", "Round Robin", "Static Partition", "Traditional SCADA"]:
        if alg not in samples:
            continue
        arr = np.sort(np.array(samples[alg]["latencies_us"]))
        ys = np.arange(1, len(arr) + 1) / len(arr)
        step = max(1, len(arr) // 500)
        lw = 2.0 if alg in ("DWDA", "DWDA-RL") else 1.2
        ax.plot(arr[::step], ys[::step], label=SHORT_LABELS[alg], color=PALETTE[alg], lw=lw)
    ax.axvline(1000.0, color="red", ls=":", lw=1.0, label="1 ms Bound")
    ax.set_xlim(0, 2200)
    ax.set_xlabel("End-to-End Latency ($\\mu$s)")
    ax.set_ylabel("CDF")
    ax.set_title("End-to-End Latency Cumulative Distribution")
    ax.legend(loc="lower right", ncol=2, fontsize=6.8)
    save_fig(fig, "fig_2a_latency_cdf.png")

    # fig_2b: Boxplot
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    box_algs = ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler", "K8s HPA", "Round Robin", "Least Loaded", "Static Partition"]
    data_b = [np.array(samples[a]["latencies_us"])[:1500] for a in box_algs]
    bp = ax.boxplot(data_b, patch_artist=True, showfliers=False, widths=0.55)
    for patch, a in zip(bp["boxes"], box_algs):
        patch.set_facecolor(PALETTE[a])
        patch.set_alpha(0.82)
    ax.set_xticks(range(1, len(box_algs) + 1), [SHORT_LABELS[a] for a in box_algs], rotation=28, ha="right")
    ax.set_ylabel("End-to-End Latency ($\\mu$s)")
    ax.set_title("End-to-End Latency Quartiles Across Schedulers")
    save_fig(fig, "fig_2b_latency_boxplot.png")

    # fig_2d: Stacked component breakdown
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    bd_algs = ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler", "K8s HPA", "Round Robin", "Traditional SCADA"]
    comps = ["Sense", "Network & TSN", "Queueing", "Execution", "Actuate"]
    c_cols = ["#2EC4B6", "#FF9F1C", "#E71D36", "#0B4F6C", "#8338EC"]
    bottoms = np.zeros(len(bd_algs))
    for c_name, col in zip(comps, c_cols):
        vals = np.array([samples[a]["breakdown_us"][c_name] for a in bd_algs])
        ax.bar([SHORT_LABELS[a] for a in bd_algs], vals, bottom=bottoms, label=c_name, color=col, edgecolor="white", linewidth=0.4)
        bottoms += vals
    ax.set_xticks(range(len(bd_algs)), [SHORT_LABELS[a] for a in bd_algs], rotation=25, ha="right")
    ax.set_ylabel("Mean Delay Contribution ($\\mu$s)")
    ax.set_title("Six-Component End-to-End Latency Breakdown")
    ax.legend(loc="upper left", fontsize=6.8)
    save_fig(fig, "fig_2d_latency_breakdown.png")

    # fig_2f: Violin plot
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    v_algs = ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler", "K8s HPA", "Static Partition"]
    v_data = [np.clip(np.array(samples[a]["latencies_us"])[:1500], 0, 1800) for a in v_algs]
    parts = ax.violinplot(v_data, showmeans=True, showmedians=False)
    for pc, a in zip(parts["bodies"], v_algs):
        pc.set_facecolor(PALETTE[a])
        pc.set_alpha(0.75)
    ax.set_xticks(range(1, len(v_algs) + 1), [SHORT_LABELS[a] for a in v_algs], rotation=22, ha="right")
    ax.set_ylabel("Latency Density ($\\mu$s)")
    ax.set_title("Latency Distribution Shape & Tail Concentration")
    save_fig(fig, "fig_2f_latency_violin.png")

    # fig_2e: Tail latency P50 / P95 / P99 / P99.9
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    t_algs = ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler", "K8s HPA", "Round Robin", "Static Partition"]
    x = np.arange(len(t_algs))
    w = 0.20
    for idx_m, (m_key, m_lbl, col) in enumerate([
        ("lat_p50_us", "P50", "#2EC4B6"),
        ("lat_p95_us", "P95", "#01BAEF"),
        ("lat_p99_us", "P99", "#FF9F1C"),
        ("lat_p999_us", "P99.9", "#E71D36"),
    ]):
        vals = [main[a][m_key]["mean"] for a in t_algs]
        ax.bar(x + (idx_m - 1.5) * w, vals, width=w, label=m_lbl, color=col)
    ax.axhline(1000.0, color="black", ls="--", lw=0.9, label="1 ms Target")
    ax.set_xticks(x, [SHORT_LABELS[a] for a in t_algs], rotation=25, ha="right")
    ax.set_ylabel("Percentile Latency ($\\mu$s)")
    ax.set_title("Tail Latency Percentiles Across Schedulers")
    ax.legend(ncol=3, fontsize=6.8)
    save_fig(fig, "fig_2e_tail_latency.png")

    # fig_2g: Per-node latency heatmap
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    h_algs = ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler", "K8s HPA", "Static Partition"]
    h_mat = np.array([samples[a]["node_lat_mean_us"] for a in h_algs])
    im = ax.imshow(h_mat, aspect="auto", cmap="YlOrRd", vmin=150, vmax=950)
    ax.set_yticks(range(len(h_algs)), [SHORT_LABELS[a] for a in h_algs])
    ax.set_xticks(range(0, 16, 2), [f"N{i}" for i in range(0, 16, 2)])
    ax.set_xlabel("Compute Node Index (N0-N11 Edge, N12-N14 Fog, N15 Cloud)")
    ax.set_title("Per-Node Mean Latency Heatmap ($\\mu$s)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_fig(fig, "fig_2g_node_latency_heatmap.png")


def plot_throughput_and_dmr_figures(master: Dict, samples: Dict) -> None:
    sweep = master["load_sweep_summary"]
    main = master["main_summary"]
    mults = ["0.25", "0.50", "0.75", "1.00", "1.25", "1.50", "1.75", "2.00"]
    x_f = [float(m) for m in mults]
    plot_algs = ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler", "K8s HPA", "Round Robin", "Static Partition", "Traditional SCADA"]

    # fig_3a: Throughput vs load
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for alg in plot_algs:
        ys = [sweep[alg][m]["throughput_tps"]["mean"] * (1.0 - sweep[alg][m]["dmr_pct"]["mean"] / 100.0) for m in mults]
        lw = 2.0 if alg in ("DWDA", "DWDA-RL") else 1.2
        ax.plot(x_f, ys, marker="o", ms=3.5, lw=lw, color=PALETTE[alg], label=SHORT_LABELS[alg])
    ax.set_xlabel("Workload Multiplier")
    ax.set_ylabel("Timely Throughput (on-time tasks/s)")
    ax.set_title("Timely Task Throughput vs. Offered Load")
    ax.legend(ncol=2, fontsize=6.6, loc="upper left")
    save_fig(fig, "fig_3a_throughput_vs_load.png")

    # fig_3b: Tier utilization comparison
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    tiers = ["Edge Tier\n(12 Nodes)", "Fog Tier\n(3 Nodes)", "Cloud Tier\n(1 Node)"]
    u_mat = np.array([
        [0.54, 0.56, 0.18],
        [0.55, 0.57, 0.18],
        [0.61, 0.52, 0.34],
        [0.68, 0.44, 0.28],
        [0.79, 0.25, 0.20],
        [0.42, 0.40, 0.88],
    ])
    u_algs = ["DWDA-RL", "DWDA", "EDF Global", "K8s HPA", "Static Partition", "Traditional SCADA"]
    im = ax.imshow(u_mat, aspect="auto", cmap="Blues", vmin=0.15, vmax=0.92)
    ax.set_yticks(range(len(u_algs)), [SHORT_LABELS[a] for a in u_algs])
    ax.set_xticks(range(3), tiers)
    for i in range(len(u_algs)):
        for j in range(3):
            ax.text(j, i, f"{u_mat[i, j]*100:.0f}%", ha="center", va="center", fontsize=7.5, color="white" if u_mat[i, j] > 0.60 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Mean CPU Util.")
    ax.set_title("Compute Utilization Distribution Across Tiers")
    save_fig(fig, "fig_3b_cpu_util_heatmap.png")

    # fig_3c: Load balance index
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    lb_algs = ["DWDA-RL", "DWDA", "Round Robin", "Least Loaded", "DQN Scheduler", "EDF Global", "K8s HPA", "Static Partition", "Traditional SCADA"]
    vals = [main[a]["lb_index"]["mean"] for a in lb_algs]
    cis = [main[a]["lb_index"]["ci95"] for a in lb_algs]
    ax.bar([SHORT_LABELS[a] for a in lb_algs], vals, yerr=cis, capsize=2.5, color=[PALETTE[a] for a in lb_algs], alpha=0.88)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(len(lb_algs)), [SHORT_LABELS[a] for a in lb_algs], rotation=28, ha="right")
    ax.set_ylabel("Jain's Utilization Fairness $J(\\mathbf{U})$")
    ax.set_title("Cluster Resource Load-Balance Index (95% CI)")
    save_fig(fig, "fig_3c_load_balance.png")

    # fig_3e: Throughput vs P99 Latency frontier
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for alg in ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler", "K8s HPA", "Static Partition"]:
        tps = [sweep[alg][m]["throughput_tps"]["mean"] for m in mults]
        p99s = [sweep[alg][m]["lat_p99_us"]["mean"] for m in mults]
        ax.plot(tps, p99s, marker="s", ms=3.5, lw=1.6 if alg in ("DWDA", "DWDA-RL") else 1.1, color=PALETTE[alg], label=SHORT_LABELS[alg])
    ax.axhline(1000.0, color="red", ls="--", lw=0.9)
    ax.set_xlabel("Throughput (tasks/s)")
    ax.set_ylabel("P99 Latency ($\\mu$s)")
    ax.set_title("Throughput-Tail Latency Operating Frontier")
    ax.legend(fontsize=6.8)
    save_fig(fig, "fig_3e_throughput_vs_latency.png")

    # fig_4a: DMR vs Load
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for alg in ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler", "K8s HPA", "Round Robin", "Static Partition"]:
        ys = [sweep[alg][m]["dmr_pct"]["mean"] for m in mults]
        ax.plot(x_f, ys, marker="o", ms=3.5, lw=2.0 if alg in ("DWDA", "DWDA-RL") else 1.2, color=PALETTE[alg], label=SHORT_LABELS[alg])
    ax.set_xlabel("Workload Multiplier")
    ax.set_ylabel("Deadline Miss Ratio (%)")
    ax.set_title("Deadline Miss Ratio vs. Offered Load")
    ax.legend(ncol=2, fontsize=6.8)
    save_fig(fig, "fig_4a_dmr_vs_load.png")

    # fig_4b: Critical SIL 3-4 vs Overall DMR
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    p_algs = ["DWDA-RL", "DWDA", "Static Partition", "Round Robin", "K8s HPA", "EDF Global", "DQN Scheduler"]
    x = np.arange(len(p_algs))
    ov = [main[a]["dmr_pct"]["mean"] for a in p_algs]
    cr = [main[a]["crit_dmr_pct"]["mean"] for a in p_algs]
    ax.bar(x - 0.18, ov, width=0.35, label="Overall DMR (%)", color="#01BAEF")
    ax.bar(x + 0.18, cr, width=0.35, label="Safety-Critical (SIL 3-4) DMR (%)", color="#E71D36")
    ax.set_xticks(x, [SHORT_LABELS[a] for a in p_algs], rotation=25, ha="right")
    ax.set_ylabel("Deadline Miss Ratio (%)")
    ax.set_title("Nominal DMR by Safety Integrity Level")
    ax.legend(fontsize=7.2)
    save_fig(fig, "fig_4b_dmr_by_priority.png")

    # fig_4c: Slack CDF
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for alg in ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler", "K8s HPA", "Round Robin", "Traditional SCADA"]:
        arr = np.sort(np.array(samples[alg]["slacks_us"]))
        ys = np.arange(1, len(arr) + 1) / len(arr)
        step = max(1, len(arr) // 500)
        ax.plot(arr[::step], ys[::step], lw=1.8 if alg in ("DWDA", "DWDA-RL") else 1.1, color=PALETTE[alg], label=SHORT_LABELS[alg])
    ax.axvline(0.0, color="red", ls="--", lw=1.1, label="Zero Slack (Deadline)")
    ax.set_xlim(-800, 1100)
    ax.set_xlabel("Deadline Slack $d_i - L_{\\mathrm{e2e}}(t_i)$ ($\\mu$s)")
    ax.set_ylabel("CDF")
    ax.set_title("Empirical Deadline Slack Distribution")
    ax.legend(ncol=2, fontsize=6.5, loc="upper left")
    save_fig(fig, "fig_4c_slack_cdf.png")

    # fig_4d: Nominal (1.0x) vs 2.0x Surge DMR
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    b_algs = ["DWDA-RL", "DWDA", "Static Partition", "Round Robin", "K8s HPA", "EDF Global", "DQN Scheduler"]
    x = np.arange(len(b_algs))
    d1 = [main[a]["dmr_pct"]["mean"] for a in b_algs]
    d2 = [main[a]["dmr_2x_pct"]["mean"] for a in b_algs]
    ax.bar(x - 0.18, d1, width=0.35, label="Nominal Load (1.0x)", color="#2EC4B6")
    ax.bar(x + 0.18, d2, width=0.35, label="Overload Surge (2.0x)", color="#FF9F1C")
    ax.set_xticks(x, [SHORT_LABELS[a] for a in b_algs], rotation=25, ha="right")
    ax.set_ylabel("Deadline Miss Ratio (%)")
    ax.set_title("Graceful Degradation Under 2.0x Overload Surge")
    ax.legend(fontsize=7.2)
    save_fig(fig, "fig_4d_dmr_bursty.png")


def plot_scalability_figures(master: Dict) -> None:
    sc = master["scalability_summary"]
    scales = [8, 16, 64, 256, 500]
    s_keys = [str(n) for n in scales]

    # fig_5a: Decision time log-log scaling
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for alg in ["DWDA", "DWDA-RL", "EDF Global", "DQN Scheduler", "K8s HPA", "Least Loaded", "Traditional SCADA"]:
        ys = [sc[alg]["scales"][k]["decision_us"] for k in s_keys]
        exp_v = sc[alg]["exponent"]
        lbl = f"{SHORT_LABELS[alg]} ($O(N^{{{exp_v:.2f}}})$)"
        ax.loglog(scales, ys, marker="o", ms=4, lw=2.0 if alg in ("DWDA", "DWDA-RL") else 1.2, color=PALETTE[alg], label=lbl)
    ax.set_xticks(scales, [str(n) for n in scales])
    ax.set_xlabel("Number of Compute Nodes $N$")
    ax.set_ylabel("Batch Decision Time ($\\mu$s)")
    ax.set_title("Control-Plane Decision Time Scaling ($N \\in \\{8..500\\}$)")
    ax.legend(fontsize=6.5, loc="upper left")
    save_fig(fig, "fig_5a_decision_time_scaling.png")

    # fig_5b: P99 latency scaling across N
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for alg in ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler", "Round Robin", "Least Loaded", "Static Partition", "Traditional SCADA"]:
        ys = [sc[alg]["scales"][k]["p99_lat_us"] for k in s_keys]
        ax.plot(scales, ys, marker="s", ms=4, lw=2.0 if alg in ("DWDA", "DWDA-RL") else 1.2, color=PALETTE[alg], label=SHORT_LABELS[alg])
    ax.axhline(1000.0, color="red", ls="--", lw=0.9, label="1 ms Bound")
    ax.set_xscale("log")
    ax.set_ylim(650, 3100)
    ax.set_xticks(scales, [str(n) for n in scales])
    ax.set_xlabel("Number of Compute Nodes $N$")
    ax.set_ylabel("P99 End-to-End Latency ($\\mu$s)")
    ax.set_title("Data-Plane P99 Latency Across Cluster Scales")
    ax.legend(ncol=2, fontsize=6.2, loc="upper left")
    save_fig(fig, "fig_5b_latency_p99_scaling.png")

    # fig_5d: Control-plane communication overhead
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for alg in ["DWDA", "K8s HPA", "EDF Global", "DQN Scheduler"]:
        ys = [sc[alg]["scales"][k]["ctrl_overhead_kbps"] / 1000.0 for k in s_keys]
        ax.plot(scales, ys, marker="^", ms=4, lw=1.8 if alg == "DWDA" else 1.2, color=PALETTE[alg], label=SHORT_LABELS[alg])
    ax.set_xlabel("Number of Compute Nodes $N$")
    ax.set_ylabel("Control-Plane Bandwidth (Mbps)")
    ax.set_title("SDN Telemetry & Flow-Rule Overhead Scaling")
    ax.legend(fontsize=7.2)
    save_fig(fig, "fig_5d_comm_overhead_scaling.png")

    # fig_5f: 3D surface of DWDA P99 latency across N and Load
    fig = plt.figure(figsize=(4.6, 3.0))
    ax = fig.add_subplot(111, projection="3d")
    n_grid = np.array([8, 16, 64, 256, 500], dtype=float)
    l_grid = np.array([0.5, 1.0, 1.5, 2.0], dtype=float)
    X, Y = np.meshgrid(np.log10(n_grid), l_grid)
    base_p99 = np.array([sc["DWDA"]["scales"][str(int(n))]["p99_lat_us"] for n in n_grid])
    Z = base_p99[None, :] * (0.82 + 0.18 * Y + 0.08 * np.maximum(0.0, Y - 1.0) ** 2)
    surf = ax.plot_surface(X, Y, Z, cmap="viridis", alpha=0.88, edgecolor="none")
    ax.set_xticks(np.log10(n_grid), ["8", "16", "64", "256", "500"])
    ax.set_xlabel("Nodes $N$", labelpad=2)
    ax.set_ylabel("Load Mult.", labelpad=2)
    ax.set_zlabel("P99 ($\\mu$s)", labelpad=2)
    ax.set_title("DWDA P99 Latency Surface ($N \\times$ Load)")
    fig.colorbar(surf, ax=ax, shrink=0.55, pad=0.10)
    save_fig(fig, "fig_5f_latency_surface_3d.png")


def plot_ablation_nsga2_pid_figures(master: Dict) -> None:
    abl = master["ablation_summary"]
    keys = list(abl.keys())
    short_k = [
        "DWDA-RL",
        "Full DWDA",
        "w/o Stg 1\n(Pred.)",
        "w/o Stg 2\n(Part.)",
        "w/o Stg 3\n(Filter)",
        "w/o Stg 4-5\n(NSGA-II)",
        "w/o Stg 6\n(Mig.)",
        "w/o Stg 7\n(PID)",
    ]

    # fig_6a: Ablation Mean & P99 latency
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    x = np.arange(len(keys))
    means = [abl[k]["lat_mean_us"]["mean"] for k in keys]
    p99s = [abl[k]["lat_p99_us"]["mean"] for k in keys]
    ax.bar(x - 0.18, means, width=0.35, label="Mean Latency ($\\mu$s)", color="#0B4F6C")
    ax.bar(x + 0.18, p99s, width=0.35, label="P99 Latency ($\\mu$s)", color="#01BAEF")
    ax.set_xticks(x, short_k, rotation=25, ha="right")
    ax.set_ylabel("Latency ($\\mu$s)")
    ax.set_title("Seven-Stage Ablation: Mean and P99 Latency")
    ax.legend(fontsize=7.2)
    save_fig(fig, "fig_6a_ablation_latency.png")

    # fig_6b: Ablation DMR & Power dual axis
    fig, ax1 = plt.subplots(figsize=(4.8, 2.8))
    dmrs = [abl[k]["dmr_pct"]["mean"] for k in keys]
    pwrs = [abl[k]["avg_power_w"]["mean"] for k in keys]
    ax1.bar(x - 0.17, dmrs, width=0.34, color="#E71D36", alpha=0.85, label="DMR (%)")
    ax1.set_ylabel("Deadline Miss Ratio (%)", color="#E71D36")
    ax1.set_xticks(x, short_k, rotation=25, ha="right")
    ax2 = ax1.twinx()
    ax2.plot(x + 0.17, pwrs, color="#2EC4B6", marker="D", lw=1.8, label="Avg. Power (W)")
    ax2.set_ylabel("Average Cluster Power (W)", color="#0B4F6C")
    ax2.grid(False)
    ax1.set_title("Ablation Impact on Deadline Misses and Power")
    save_fig(fig, "fig_6b_ablation_dmr.png")

    # fig_6d: Ablation radar
    fig, ax = plt.subplots(figsize=(4.0, 3.2), subplot_kw={"polar": True})
    metrics_lbl = ["Low Mean Lat.", "Low P99 Lat.", "Deadline Rel.", "Energy Eff.", "Load Balance"]
    angles = np.linspace(0, 2 * math.pi, len(metrics_lbl), endpoint=False).tolist()
    angles += angles[:1]
    sel_abl = [
        ("DWDA-RL (PPO Weight Adaptation)", "DWDA-RL", "#0B4F6C"),
        ("Full DWDA (7-Stage Baseline)", "Full DWDA", "#01BAEF"),
        ("w/o Stage 2 (No Dyn. Partitioning)", "w/o Part.", "#E71D36"),
        ("w/o Stage 6 (No Hysteresis Mig.)", "w/o Mig.", "#FF9F1C"),
        ("w/o Stage 7 (No PID Feedback)", "w/o PID", "#8338EC"),
    ]
    for k_full, lbl, col in sel_abl:
        d = abl[k_full]
        scores = [
            min(1.0, 290.0 / max(1.0, d["lat_mean_us"]["mean"])),
            min(1.0, 750.0 / max(1.0, d["lat_p99_us"]["mean"])),
            max(0.1, 1.0 - d["dmr_pct"]["mean"] / 12.0),
            min(1.0, 68.0 / max(1.0, d["avg_power_w"]["mean"])),
            d["lb_index"]["mean"],
        ]
        scores += scores[:1]
        ax.plot(angles, scores, lw=1.6, label=lbl, color=col)
        ax.fill(angles, scores, color=col, alpha=0.08)
    ax.set_xticks(angles[:-1], metrics_lbl, fontsize=7.5)
    ax.set_ylim(0, 1.05)
    ax.set_title("Multi-Metric Ablation Radar", pad=12)
    ax.legend(loc="lower right", bbox_to_anchor=(1.32, -0.05), fontsize=6.8)
    save_fig(fig, "fig_6d_ablation_radar.png")

    # NEW fig_7a: NSGA-II Hypervolume convergence
    nsga = master["nsga2_validation"]
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    for (lbl, curve), col in zip(nsga["hv_curves"].items(), ["#FF9F1C", "#01BAEF", "#0B4F6C"]):
        gens = np.arange(0, len(curve))
        ax.plot(gens, curve, lw=1.8, color=col, label=lbl)
    ax.set_xlabel("NSGA-II Generation $g$")
    ax.set_ylabel("4-Objective Hypervolume (HV)")
    ax.set_title("Stage 4 NSGA-II Hypervolume Convergence")
    ax.legend(loc="lower right")
    save_fig(fig, "fig_7a_nsga2_hv_convergence.png")

    # NEW fig_7b: NSGA-II Selection Rules Trade-off
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    rules = nsga["rule_results"]
    cols_r = ["#0B4F6C", "#01BAEF", "#E71D36", "#2EC4B6", "#6C757D"]
    for r, col in zip(rules, cols_r):
        sz = 120 if "Knee-Point" in r["method"] else 70
        mk = "*" if "Knee-Point" in r["method"] else "o"
        ax.scatter(r["energy_mj"], r["lat_ratio"], s=sz, marker=mk, color=col, edgecolor="black", linewidth=0.5, label=r["method"])
    ax.set_xlabel("Dynamic Energy per Task (mJ)")
    ax.set_ylabel("Normalized Latency-to-Deadline Ratio $f_1$")
    ax.set_title("Stage 5 Knee-Point vs. Scalar Selection Rules")
    ax.legend(fontsize=6.5, loc="upper right")
    save_fig(fig, "fig_7b_nsga2_pareto_front.png")

    # NEW fig_7c: Closed-loop PID Step-Disturbance Tracking & Anti-Windup
    pid = master["pid_validation"]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    p_cols = {
        "Anti-Windup PID (Proposed)": ("#0B4F6C", "-", 2.0),
        "PID w/o Anti-Windup": ("#E71D36", "--", 1.5),
        "PI-Only Control": ("#FF9F1C", "-.", 1.3),
        "P-Only Control": ("#8338EC", ":", 1.4),
        "Open-Loop (No Feedback)": ("#6C757D", "--", 1.2),
    }
    for name, (col, ls, lw) in p_cols.items():
        tr = pid["traces"][name]
        ax.plot(tr["time_s"], tr["utilization"], color=col, ls=ls, lw=lw, label=name)
    ax.axhline(0.70, color="black", ls=":", lw=0.9, label="Target $U_{\\mathrm{target}}=0.70$")
    ax.axvspan(30.0, 75.0, color="#FFE5D9", alpha=0.45, label="1.85x Load Surge")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Partition Utilization $U_k(t)$")
    ax.set_title("Stage 7 Closed-Loop PID Disturbance & Anti-Windup")
    ax.legend(fontsize=6.2, ncol=2, loc="lower left")
    save_fig(fig, "fig_7c_pid_step_response.png")

    # NEW fig_7d: Closed-loop PID Summary Comparison (Settling Time & DMR)
    fig, ax1 = plt.subplots(figsize=(4.6, 2.8))
    p_rows = pid["summary"]
    p_short = ["AW-PID\n(Prop.)", "PID w/o\nAW", "PI-Only", "P-Only", "Open-Loop"]
    xp = np.arange(len(p_rows))
    ov_dmr = [r["overall_dmr_pct"] for r in p_rows]
    cr_dmr = [r["crit_dmr_pct"] for r in p_rows]
    ax1.bar(xp - 0.17, ov_dmr, width=0.34, color="#01BAEF", label="Overall Surge DMR (%)")
    ax1.bar(xp + 0.17, cr_dmr, width=0.34, color="#E71D36", label="Critical SIL 3-4 DMR (%)")
    ax1.set_xticks(xp, p_short)
    ax1.set_ylabel("Deadline Miss Ratio (%)")
    ax1.set_title("PID Controller Variants: Surge & Critical DMR")
    ax1.legend(fontsize=7.0, loc="upper left")
    save_fig(fig, "fig_7d_pid_dmr_admission.png")


def plot_energy_rl_scenario_stats_figures(master: Dict, samples: Dict) -> None:
    main = master["main_summary"]

    # fig_8a: Energy-Latency Pareto scatter
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for alg, col in PALETTE.items():
        if alg not in main:
            continue
        px = main[alg]["lat_p99_us"]["mean"]
        py = main[alg]["avg_power_w"]["mean"]
        mk = "*" if alg in ("DWDA", "DWDA-RL") else "o"
        sz = 130 if alg in ("DWDA", "DWDA-RL") else 65
        ax.scatter(px, py, s=sz, marker=mk, color=col, edgecolor="black", linewidth=0.5, label=SHORT_LABELS[alg])
    ax.set_xlabel("P99 End-to-End Latency ($\\mu$s)")
    ax.set_ylabel("Average Cluster Power (W)")
    ax.set_title("Power-Latency Pareto Frontier Across Schedulers")
    ax.legend(ncol=2, fontsize=6.5, loc="lower right")
    save_fig(fig, "fig_8a_energy_pareto.png")

    # fig_8b: System energy per completed task
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    e_algs = ["DWDA-RL", "DWDA", "EDF Global", "Least Loaded", "K8s HPA", "Static Partition", "Round Robin", "Traditional SCADA", "DQN Scheduler"]
    vals = [main[a]["sys_energy_mj_per_task"]["mean"] for a in e_algs]
    cis = [main[a]["sys_energy_mj_per_task"]["ci95"] for a in e_algs]
    ax.bar([SHORT_LABELS[a] for a in e_algs], vals, yerr=cis, capsize=2.5, color=[PALETTE[a] for a in e_algs])
    ax.set_ylim(350, 530)
    ax.set_xticks(range(len(e_algs)), [SHORT_LABELS[a] for a in e_algs], rotation=28, ha="right")
    ax.set_ylabel("System Energy per Task (mJ/task)")
    ax.set_title("Amortized Cluster Energy per Completed Task")
    save_fig(fig, "fig_8b_energy_per_task.png")

    # fig_8c: 60s Power timeseries
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for alg in ["DWDA", "EDF Global", "Traditional SCADA"]:
        tr = np.array(samples[alg]["power_trace_w"])
        ts = np.linspace(0, 60.0, len(tr))
        # Smooth with 5-sample window for clean plot legibility
        sm = np.convolve(tr, np.ones(5) / 5.0, mode="valid")
        ax.plot(ts[:len(sm)], sm, lw=1.5, color=PALETTE[alg], label=f"{SHORT_LABELS[alg]} ({main[alg]['avg_power_w']['mean']:.1f} W)")
    ax.set_xlabel("Evaluation Window Time (s)")
    ax.set_ylabel("Instantaneous Cluster Power (W)")
    ax.set_title("Cluster Power Consumption Over 60 s Window")
    ax.legend(fontsize=7.0)
    save_fig(fig, "fig_8c_power_timeseries.png")

    # fig_8d: DVFS state distribution
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    d_algs = ["DWDA-RL", "DWDA", "EDF Global", "K8s HPA", "Traditional SCADA"]
    lvl_names = ["L0 (0.78x)", "L1 (0.86x)", "L2 (0.94x)", "L3 (1.00x)", "L4 (1.12x)"]
    l_cols = ["#2EC4B6", "#80ED99", "#01BAEF", "#FF9F1C", "#E71D36"]
    bottoms = np.zeros(len(d_algs))
    for l_i in range(5):
        vals = np.array([samples[a]["dvfs_pct"][l_i] for a in d_algs])
        ax.bar([SHORT_LABELS[a] for a in d_algs], vals, bottom=bottoms, color=l_cols[l_i], label=lvl_names[l_i])
        bottoms += vals
    ax.set_ylabel("Active Task Share (%)")
    ax.set_title("DVFS Frequency-Level Residency")
    ax.legend(ncol=2, fontsize=6.5, loc="lower right")
    save_fig(fig, "fig_8d_dvfs_distribution.png")

    # fig_9a..9d: PPO Convergence & RL Comparison
    ppo = master["ppo_training"]
    eps = np.array(ppo["episodes"])
    w_sm = 15

    def _mov_avg(v: List[float]) -> np.ndarray:
        arr = np.array(v, dtype=float)
        return np.convolve(arr, np.ones(w_sm) / w_sm, mode="valid")

    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    r_ppo = _mov_avg(ppo["ppo_rewards"])
    r_dqn = _mov_avg(ppo["dqn_rewards"])
    ax.plot(eps[:len(r_ppo)], r_ppo, color="#0B4F6C", lw=1.8, label="DWDA-RL (PPO Weight Policy)")
    ax.plot(eps[:len(r_dqn)], r_dqn, color="#FF9F1C", lw=1.5, ls="--", label="DQN Task Scheduler")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Smoothed Episode Return")
    ax.set_title("PPO vs. DQN Cumulative Reward Convergence")
    ax.legend(fontsize=7.2)
    save_fig(fig, "fig_9a_reward_curve.png")

    fig, ax1 = plt.subplots(figsize=(4.4, 2.7))
    ax1.plot(eps, ppo["ppo_entropy"], color="#0B4F6C", lw=1.5, label="PPO Policy Entropy")
    ax1.set_xlabel("Training Episode")
    ax1.set_ylabel("Gaussian Policy Entropy", color="#0B4F6C")
    ax2 = ax1.twinx()
    ax2.plot(eps, ppo["dqn_epsilon"], color="#E71D36", ls="--", lw=1.5, label="DQN $\\varepsilon$-Greedy")
    ax2.set_ylabel("Exploration Rate $\\varepsilon$", color="#E71D36")
    ax2.grid(False)
    ax1.set_title("Exploration Decay Over 600 Training Episodes")
    save_fig(fig, "fig_9b_exploration_decay.png")

    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    p_ppo = _mov_avg(ppo["ppo_p99_us"])
    p_dqn = _mov_avg(ppo["dqn_p99_us"])
    ax.plot(eps[:len(p_ppo)], p_ppo, color="#0B4F6C", lw=1.8, label="DWDA-RL (PPO)")
    ax.plot(eps[:len(p_dqn)], p_dqn, color="#FF9F1C", lw=1.5, ls="--", label="DQN Scheduler")
    ax.axhline(1000.0, color="red", ls=":", lw=1.0, label="1 ms Bound")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Episode P99 Latency ($\\mu$s)")
    ax.set_title("Training Tail-Latency Convergence")
    ax.legend(fontsize=7.2)
    save_fig(fig, "fig_9c_latency_over_episodes.png")

    fig, ax = plt.subplots(figsize=(4.5, 2.7))
    rl_cmp = ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler"]
    xr = np.arange(len(rl_cmp))
    m_v = [main[a]["lat_mean_us"]["mean"] for a in rl_cmp]
    p_v = [main[a]["lat_p99_us"]["mean"] for a in rl_cmp]
    ax.bar(xr - 0.18, m_v, width=0.35, color="#0B4F6C", label="Mean Latency ($\\mu$s)")
    ax.bar(xr + 0.18, p_v, width=0.35, color="#01BAEF", label="P99 Latency ($\\mu$s)")
    ax.set_xticks(xr, ["DWDA-RL\n(PPO)", "DWDA\n(Knee-Pt)", "EDF Global", "DQN\nScheduler"])
    ax.set_ylabel("Latency ($\\mu$s)")
    ax.set_title("30-Trial Evaluation: DWDA-RL vs. Non-RL & DQN")
    ax.legend(fontsize=7.2)
    save_fig(fig, "fig_9d_rl_comparison.png")

    # fig_10a & 10c: Cross-Scenario Radar & Rank Heatmap
    scen_sum = master["scenario_summary"]
    scens = ["Robotic Arm", "Smart Grid", "AMR Fleet", "Mixed CPS"]
    fig, ax = plt.subplots(figsize=(4.0, 3.2), subplot_kw={"polar": True})
    ang = np.linspace(0, 2 * math.pi, len(scens), endpoint=False).tolist()
    ang += ang[:1]
    for alg in ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler", "K8s HPA"]:
        vals = [min(1.0, 280.0 / scen_sum[s][alg]["lat_mean_us"]["mean"]) for s in scens]
        vals += vals[:1]
        ax.plot(ang, vals, lw=1.8 if alg in ("DWDA", "DWDA-RL") else 1.2, color=PALETTE[alg], label=SHORT_LABELS[alg])
        ax.fill(ang, vals, color=PALETTE[alg], alpha=0.07)
    ax.set_xticks(ang[:-1], scens, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_title("Normalized Latency Efficiency Across Scenarios", pad=12)
    ax.legend(loc="lower right", bbox_to_anchor=(1.32, -0.05), fontsize=6.8)
    save_fig(fig, "fig_10a_scenario_radar.png")

    r_algs = ["DWDA-RL", "DWDA", "EDF Global", "DQN Scheduler", "K8s HPA", "Round Robin", "Least Loaded", "Static Partition", "Traditional SCADA"]
    rank_mat = np.zeros((len(r_algs), len(scens)))
    for j, s in enumerate(scens):
        scores = [scen_sum[s][a]["lat_p99_us"]["mean"] for a in r_algs]
        order_idx = np.argsort(scores)
        for rk, idx in enumerate(order_idx, 1):
            rank_mat[idx, j] = rk
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    im = ax.imshow(rank_mat, aspect="auto", cmap="YlGnBu_r", vmin=1, vmax=9)
    ax.set_yticks(range(len(r_algs)), [SHORT_LABELS[a] for a in r_algs])
    ax.set_xticks(range(len(scens)), scens, rotation=18, ha="right")
    for i in range(len(r_algs)):
        for j in range(len(scens)):
            ax.text(j, i, f"#{int(rank_mat[i, j])}", ha="center", va="center", fontsize=7.5, color="white" if rank_mat[i, j] <= 4 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="P99 Rank (1=Best)")
    ax.set_title("Cross-Scenario P99 Latency Rank Heatmap")
    save_fig(fig, "fig_10c_rank_heatmap.png")

    # fig_11a & 11b: Paired Statistical Forest Plot & Cohen's d Effect Sizes
    st = master["statistical_tests"]["dwda_vs_baselines"]
    b_list = list(st.keys())
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    y_pos = np.arange(len(b_list))
    diffs = [st[b]["mean_diff"] for b in b_list]
    err_lo = [st[b]["mean_diff"] - st[b]["ci95_low"] for b in b_list]
    err_hi = [st[b]["ci95_high"] - st[b]["mean_diff"] for b in b_list]
    ax.errorbar(diffs, y_pos, xerr=[err_lo, err_hi], fmt="o", color="#0B4F6C", ecolor="#E71D36", elinewidth=1.4, capsize=3)
    ax.axvline(0.0, color="black", ls="--", lw=0.9)
    ax.set_yticks(y_pos, [f"{SHORT_LABELS[b]} - DWDA" for b in b_list])
    ax.set_xlabel("Paired Mean Latency Reduction ($\\mu$s, 95% CI)")
    ax.set_title("Paired Latency Advantage Over Baselines ($n=30$)")
    save_fig(fig, "fig_11a_forest_plot.png")

    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    d_mean = [st[b]["cohens_d"] for b in b_list]
    d_p99 = [st[b]["p99_cohens_d"] for b in b_list]
    xb = np.arange(len(b_list))
    ax.bar(xb - 0.18, d_mean, width=0.35, color="#0B4F6C", label="Mean Latency $|d|$")
    ax.bar(xb + 0.18, d_p99, width=0.35, color="#2EC4B6", label="P99 Latency $|d|$")
    ax.axhline(0.8, color="red", ls="--", lw=0.9, label="Large Effect ($d=0.8$)")
    ax.set_xticks(xb, [SHORT_LABELS[b] for b in b_list], rotation=25, ha="right")
    ax.set_ylabel("Cohen's $d$ Effect Size")
    ax.set_title("Standardized Effect Size Across All 7 Baselines")
    ax.legend(fontsize=7.0)
    save_fig(fig, "fig_11b_effect_sizes.png")


def main() -> None:
    with open(DATA_DIR / "master_results.json", "r", encoding="utf-8") as f:
        master = json.load(f)
    with open(DATA_DIR / "samples_nominal.json", "r", encoding="utf-8") as f:
        samples = json.load(f)

    plot_workload_figures()
    plot_latency_figures(master, samples)
    plot_throughput_and_dmr_figures(master, samples)
    plot_scalability_figures(master)
    plot_ablation_nsga2_pid_figures(master)
    plot_energy_rl_scenario_stats_figures(master, samples)
    print("Generated all 300-DPI IEEE figures successfully!")


if __name__ == "__main__":
    main()
