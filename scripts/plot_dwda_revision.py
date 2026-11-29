#!/usr/bin/env python3
"""Figures and a numeric digest for the revised DWDA manuscript.

Reads data/results_dwda_revision/*.json, writes vector figures to
Review/DWDA_Revision/figures/ and the digest of every number quoted in the
manuscript to data/results_dwda_revision/digest.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_dwda_revision import ABLATIONS, ALGS, BASELINES, holm, paired, summarize  # noqa: E402

RES = ROOT / "data" / "results_dwda_revision"
FIG = ROOT / "Review" / "DWDA_Revision" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Validated categorical palette (fixed order); DWDA and DWDA-RL share slot 1 (solid / dashed).
STYLE = {
    "DWDA":              dict(c="#257de0", ls="-",  m="o"),
    "DWDA-RL":           dict(c="#257de0", ls="--", m="s"),
    "EDF Global":        dict(c="#f47230", ls="-",  m="^"),
    "Least Loaded":      dict(c="#00b894", ls="-",  m="v"),
    "K8s HPA":           dict(c="#f2a600", ls="-",  m="D"),
    "DQN Scheduler":     dict(c="#ee7fac", ls="-",  m="P"),
    "Round Robin":       dict(c="#008a17", ls="-",  m="X"),
    "Static Partition":  dict(c="#6a4ce2", ls="-",  m="<"),
    "Traditional SCADA": dict(c="#ec4647", ls="-",  m=">"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "lines.markersize": 4, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
W1, W2 = 3.45, 7.1


def load(name):
    with open(RES / name) as f:
        return json.load(f)


def m(rows, key):
    return float(np.mean([r[key] for r in rows]))


def ci(rows, key):
    v = np.array([r[key] for r in rows], dtype=float)
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0


def fig_legend(fig, ax, ncol=5, y=-0.02):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, ncol=ncol, loc="upper center", bbox_to_anchor=(0.5, y), frameon=False, fontsize=6.5)


def letter(ax, s):
    ax.set_title(s, loc="left", fontsize=8, color=INK)


def main():
    main_r = load("main.json")
    extra = load("extra.json")
    samples = load("samples_main.json")
    timing = load("timing.json")
    nsga = load("nsga.json")
    ppo = load("ppo_info.json")
    dqn = load("dqn_info.json")
    lstm = load("lstm_info.json")
    dig = {}

    # ---------------- summaries and statistics
    dig["main"] = {a: summarize(main_r[f"main::{a}"]) for a in ALGS}
    dig["stateless"] = {a: summarize(main_r[f"stateless::{a}"]) for a in ALGS}
    dig["load"] = {}
    for mult in ("0.5", "0.75", "1.0", "1.25", "1.5", "1.75", "2.0"):
        dig["load"][mult] = {a: summarize(main_r[f"main::{a}"] if mult == "1.0" else main_r[f"load::{mult}::{a}"])
                             for a in ALGS}
    dig["ablation"] = {"Full DWDA": dig["main"]["DWDA"]}
    for name, _ in ABLATIONS:
        dig["ablation"][name] = summarize(main_r[f"ablation::{name}"])
    stat = {}
    for key in ("lat_mean_us", "lat_p99_us", "dmr_pct", "crit_dmr_pct", "energy_kj"):
        rows = {b: paired(main_r["main::DWDA"], main_r[f"main::{b}"], key) for b in BASELINES}
        adj_t = holm([rows[b]["p_t"] for b in BASELINES])
        adj_w = holm([rows[b]["p_w"] for b in BASELINES])
        for b, pt, pw in zip(BASELINES, adj_t, adj_w):
            rows[b]["p_t_holm"], rows[b]["p_w_holm"] = pt, pw
        rows["DWDA-RL"] = paired(main_r["main::DWDA"], main_r["main::DWDA-RL"], key)
        stat[key] = rows
    abl_stat = {}
    for name, _ in ABLATIONS:
        abl_stat[name] = {k: paired(main_r["main::DWDA"], main_r[f"ablation::{name}"], k)
                          for k in ("lat_p99_us", "dmr_pct", "crit_dmr_pct", "energy_kj", "lat_mean_us")}
    dig["stats"] = stat
    dig["ablation_stats"] = abl_stat
    # overload stats
    dig["stats_2x"] = {b: paired(main_r["load::2.0::DWDA"], main_r[f"load::2.0::{b}"], "dmr_pct") for b in BASELINES}
    # scenarios
    dig["scen"] = {}
    for scen in ("Robotic Arm", "Smart Grid", "AMR Fleet", "Mixed CPS"):
        dig["scen"][scen] = {}
        for a in ALGS:
            rows = main_r[f"main::{a}"][:15] if scen == "Mixed CPS" else extra[f"scen::{scen}::{a}"]
            dig["scen"][scen][a] = {k: m(rows, k) for k in ("lat_p99_us", "dmr_pct", "crit_dmr_pct", "lat_mean_us")}
    for scen in dig["scen"]:
        order = sorted(ALGS, key=lambda a: dig["scen"][scen][a]["dmr_pct"])
        for r, a in enumerate(order, 1):
            dig["scen"][scen][a]["rank_dmr"] = r
    # dwell
    dig["dwell"] = {}
    for dw in ("1.0", "2.0", "4.0", "8.0", "16.0"):
        dig["dwell"][dw] = {}
        for a in ("DWDA", "EDF Global", "DQN Scheduler", "Traditional SCADA"):
            rows = main_r[f"main::{a}"][:10] if dw == "4.0" else extra[f"dwell::{dw}::{a}"]
            dig["dwell"][dw][a] = {k: m(rows, k) for k in ("dmr_pct", "lat_p99_us", "crit_dmr_pct")}
    # scale
    dig["scale"] = {}
    for n in ("8", "16", "64", "256", "500"):
        dig["scale"][n] = {}
        for a in ALGS:
            rows = main_r[f"main::{a}"][:8] if n == "16" else extra[f"scale::{n}::{a}"]
            dig["scale"][n][a] = {k: m(rows, k) for k in ("lat_p99_us", "dmr_pct", "crit_dmr_pct", "offered_tps")}
            dig["scale"][n][a]["n_seeds"] = len(rows)
            dig["scale"][n][a]["n_switches"] = rows[0]["n_switches"]
            dig["scale"][n][a]["n_devices"] = rows[0]["n_devices"]
            dig["scale"][n][a]["n_zones"] = rows[0]["n_zones"]
    dig["timing"] = timing
    ns = np.array([8, 16, 64, 256, 500])
    pipe = np.array([timing[str(n)]["DWDA"]["pipeline_us_mean"] for n in ns])
    sl, ic, rv, _, _ = stats.linregress(np.log(ns), np.log(pipe))
    sl2, _, rv2, _, _ = stats.linregress(np.log(ns[1:]), np.log(pipe[1:]))
    dig["pipeline_fit"] = {"exponent_all": sl, "r2_all": rv ** 2, "exponent_16_500": sl2, "r2_16_500": rv2 ** 2}
    # PID
    dig["pid"] = {}
    for var in ("pid", "pid_noaw", "pi", "p", "none", "edf"):
        rows = extra[f"pid::{var}"]
        surge = []
        after = []
        before = []
        te = np.array([r["trace"]["track_err"] for r in rows])
        tt = (np.arange(te.shape[1]) + 1) * 0.1
        for r in rows:
            lg = np.array(r["trace"]["task_log"])
            sel = lambda a, b: lg[(lg[:, 0] >= a) & (lg[:, 0] < b), 1].mean() * 100  # noqa: E731
            before.append(sel(10, 25))
            surge.append(sel(25, 45))
            after.append(sel(45, 70))
        fm = np.array([r["trace"]["freq_mean"] for r in rows]).mean(axis=0)
        dig["pid"][var] = {
            "track_err_surge": float(te[:, (tt >= 25) & (tt < 45)].mean()),
            "track_err_after": float(te[:, (tt >= 45)].mean()),
            "track_err_before": float(te[:, (tt >= 10) & (tt < 25)].mean()),
            "dmr_before": float(np.mean(before)), "dmr_surge": float(np.mean(surge)), "dmr_after": float(np.mean(after)),
            "energy_kj": m(rows, "energy_kj"), "dmr_all": m(rows, "dmr_pct"), "crit_dmr_all": m(rows, "crit_dmr_pct"),
            "freq_surge": float(fm[(tt[: len(fm)] >= 25) & (tt[: len(fm)] < 45)].mean()),
            "freq_before": float(fm[(tt[: len(fm)] >= 10) & (tt[: len(fm)] < 25)].mean()),
        }
        dig["pid"][var]["_te"] = te.mean(axis=0).tolist()
        dig["pid"][var]["_freq"] = fm.tolist()
    for g in ("(0.25, 0.05, 0.025)", "(1.0, 0.2, 0.1)"):
        rows = extra[f"pidgain::{g}"]
        te = np.array([r["trace"]["track_err"] for r in rows])
        dig["pid"]["gain" + g] = {"track_err_all": float(te[:, 100:].mean()), "dmr_all": m(rows, "dmr_pct"),
                                  "energy_kj": m(rows, "energy_kj")}
    dig["pid"]["pid"]["track_err_all"] = float(np.mean(dig["pid"]["pid"]["_te"][100:]))
    # NSGA
    sens = {k: {kk: float(np.mean([x[kk] for x in v])) for kk in v[0]} for k, v in nsga["sensitivity"].items()}
    sens = {k: dict(v, hv_ratio_min=float(np.min([x["hv_ratio"] for x in nsga["sensitivity"][k]])))
            for k, v in sens.items()}
    rules = nsga["rules"]
    tm = np.array(rules["true_min_f1"])
    dig["nsga"] = {"n_instances": nsga["n_instances"], "sens": sens,
                   "space_median": float(np.median([r["space"] for r in nsga["instances"]])),
                   "space_max": float(np.max([r["space"] for r in nsga["instances"]])),
                   "front_median": float(np.median([r["true_front"] for r in nsga["instances"]])),
                   "rules": {k: np.mean(np.array(v), axis=0).tolist() for k, v in rules.items() if k != "true_min_f1"},
                   "true_min_f1": float(tm.mean()),
                   "knee_f1_gap_pct": float(np.mean((np.array(rules["knee"])[:, 0] - tm) / tm) * 100),
                   "lat_greedy_f1_gap_pct": float(np.mean((np.array(rules["lat_greedy"])[:, 0] - tm) / tm) * 100)}
    # training
    pc = ppo["curve"]
    rets = np.array([c["return"] / max(1, 1) for c in pc])
    mr = np.array([c["mean_reward"] for c in pc])
    dig["ppo"] = {"episodes": len(pc), "wall_s": ppo.get("wall_s"), "mean_reward_first20": float(mr[:20].mean()),
                  "mean_reward_last20": float(mr[-20:].mean()), "std_last": pc[-1]["std"]}
    dc = dqn["curve"]
    dig["dqn"] = {"episodes": len(dc), "dmr_first5": float(np.mean([c["dmr_pct"] for c in dc[:5]])),
                  "dmr_last5": float(np.mean([c["dmr_pct"] for c in dc[-5:]]))}
    dig["lstm"] = lstm
    with open(RES / "digest.json", "w") as f:
        json.dump(dig, f, indent=1, default=float)

    # ================= FIGURES =================
    # Fig. A: latency CDF + component breakdown
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3))
    ax = axs[0]
    for a in ALGS:
        v = np.sort(np.array(samples[a]["lat"]))
        y = np.arange(1, len(v) + 1) / len(v)
        st = STYLE[a]
        ax.plot(v, y, color=st["c"], ls=st["ls"], lw=1.2, label=a, marker=st["m"], markevery=max(1, len(v) // 6))
    ax.set_xscale("log")
    ax.set_xlabel(r"End-to-end latency ($\mu$s)")
    ax.set_ylabel("CDF")
    ax.axhline(0.99, color=INK2, lw=0.6, ls=":")
    letter(ax, "(a)")
    ax = axs[1]
    comps = [("sense_act", "Sense + actuate", "#c9c9c9"), ("network", "Network + TSN", "#8fb8ec"),
             ("state", "State fetch", "#f4b28c"), ("queue", "Queueing", "#257de0"), ("exec", "Execution", "#6a4ce2")]
    x = np.arange(len(ALGS))
    bottom = np.zeros(len(ALGS))
    for key, lab, col in comps:
        vals = np.array([samples[a]["comp"][key] for a in ALGS])
        ax.bar(x, vals, bottom=bottom, color=col, label=lab, width=0.68, edgecolor="white", linewidth=0.8)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("Traditional ", "Trad. ").replace(" Scheduler", "").replace("Static Partition", "Static P.")
                        for a in ALGS], rotation=35, ha="right")
    ax.set_ylabel(r"Mean latency component ($\mu$s)")
    ax.set_ylim(0, bottom.max() * 1.32)
    ax.legend(frameon=False, fontsize=6, ncol=3, loc="upper center")
    ax.grid(axis="x", visible=False)
    letter(ax, "(b)")
    fig.tight_layout()
    fig_legend(fig, axs[0])
    fig.savefig(FIG / "fig_latency.pdf")
    plt.close(fig)

    # Fig. B: load sweep
    loads = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3))
    for k, (key, lab) in enumerate((("dmr_pct", "Deadline miss ratio (%)"), ("lat_p99_us", r"P99 latency ($\mu$s)"))):
        ax = axs[k]
        for a in ALGS:
            st = STYLE[a]
            y = [dig["load"][str(l) if l != 1.0 else "1.0"][a][key]["mean"] for l in loads]
            e = [dig["load"][str(l) if l != 1.0 else "1.0"][a][key]["ci95"] for l in loads]
            ax.errorbar(loads, y, yerr=e, color=st["c"], ls=st["ls"], marker=st["m"], capsize=1.5, label=a, lw=1.2)
        ax.set_xlabel("Offered load (multiple of nominal)")
        ax.set_ylabel(lab)
        letter(ax, "(a)" if k == 0 else "(b)")
    fig.tight_layout()
    fig_legend(fig, axs[0])
    fig.savefig(FIG / "fig_load.pdf")
    plt.close(fig)

    # Fig. C: scalability
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3))
    ax = axs[0]
    st_names = ["S1 predict", "S2 partition", "S3 filter", "S4 NSGA-II", "S5 select", "S6 migrate"]
    stg = np.array([timing[str(n)]["DWDA"]["stage_us_mean"] for n in ns]) / 1e3
    cols = ["#c9c9c9", "#8fb8ec", "#00b894", "#257de0", "#f2a600", "#ec4647"]
    for j in (1, 3):
        ax.plot(ns, np.maximum(stg[:, j], 1e-4), color=cols[j], marker="o", lw=1.0, label=f"DWDA {st_names[j]}")
    ax.plot(ns, pipe / 1e3, color=INK, marker="s", lw=1.6, label="DWDA total (S1-S6)")
    for a in ("EDF Global", "DQN Scheduler", "Least Loaded"):
        dsp = [timing[str(n)][a]["dispatch_us_mean"] * timing[str(n)][a]["offered_tps"] * 0.5 / 1e3 for n in ns]
        ax.plot(ns, dsp, color=STYLE[a]["c"], ls=":", marker=STYLE[a]["m"], lw=1.0, label=f"{a} (dispatch per $T_s$)")
    ax.axhline(500, color=INK2, lw=0.6, ls="--")
    ax.text(150, 280, r"$T_s$ = 500 ms", fontsize=6, color=INK2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Compute nodes $N$")
    ax.set_ylabel("Control-plane time per period (ms)")
    ax.set_ylim(0.1, 4e5)
    ax.legend(frameon=False, fontsize=5.6, ncol=2, loc="upper left")
    letter(ax, "(a)")
    ax = axs[1]
    for a in ALGS:
        st = STYLE[a]
        y = [dig["scale"][str(n)][a]["dmr_pct"] for n in ns]
        ax.plot(ns, y, color=st["c"], ls=st["ls"], marker=st["m"], label=a, lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("Compute nodes $N$")
    ax.set_ylabel("Deadline miss ratio (%)")
    ax.set_yscale("log")
    ax.set_yticks([5, 10, 20, 40, 60])
    ax.set_yticklabels(["5", "10", "20", "40", "60"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    letter(ax, "(b)")
    fig.tight_layout()
    fig_legend(fig, axs[1])
    fig.savefig(FIG / "fig_scale.pdf")
    plt.close(fig)

    # Fig. D: NSGA-II validation
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.2))
    ax = axs[0]
    for pop, col, mk in (("20", "#f47230", "^"), ("40", "#257de0", "o"), ("80", "#008a17", "s")):
        c = nsga["convergence"][pop]
        ax.plot(np.arange(1, len(c) + 1), c, color=col, marker=mk, markevery=6, label=f"P = {pop}")
    ax.axhline(1.0, color=INK2, lw=0.6, ls=":")
    ax.set_xlabel("Generation")
    ax.set_ylabel("HV / HV(exact front)")
    ax.legend(frameon=False)
    letter(ax, "(a)")
    ax = axs[1]
    keys = ["20x10", "20x30", "40x10", "40x30", "40x60", "80x30", "80x60"]
    hv = [sens[k]["hv_ratio"] for k in keys]
    ms_ = [sens[k]["ms"] for k in keys]
    ax.scatter(ms_, hv, color="#257de0", s=18, zorder=3)
    for k, xx, yy in zip(keys, ms_, hv):
        ax.annotate(k.replace("x", r"$\times$"), (xx, yy), textcoords="offset points", xytext=(4, 2), fontsize=6,
                    color=INK2)
    ax.set_xlabel("NSGA-II time per sub-problem (ms)")
    ax.set_ylim(0.88, 1.01)
    ax.set_ylabel("Mean HV ratio")
    letter(ax, "(b)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_nsga.pdf")
    plt.close(fig)

    # Fig. E: PID step test
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.2))
    lab = {"pid": "PID (proposed)", "pid_noaw": "PID w/o anti-windup", "pi": "PI", "p": "P",
           "none": "ondemand governor"}
    cl = {"pid": "#257de0", "pid_noaw": "#ec4647", "pi": "#00b894", "p": "#f2a600", "none": "#666666"}
    for var in ("none", "p", "pi", "pid_noaw", "pid"):
        te = np.array(dig["pid"][var]["_te"])
        tt = (np.arange(len(te)) + 1) * 0.1
        k = 10
        sm = np.convolve(te, np.ones(k) / k, mode="valid")
        axs[0].plot(tt[k - 1:], sm, color=cl[var], lw=1.1, label=lab[var], ls="--" if var == "pid_noaw" else "-")
        fm = np.array(dig["pid"][var]["_freq"])
        axs[1].plot(((np.arange(len(fm)) + 1) * 0.1)[k - 1:], np.convolve(fm, np.ones(k) / k, mode="valid"), color=cl[var],
                    lw=1.1, label=lab[var], ls="--" if var == "pid_noaw" else "-")
    for ax in axs:
        ax.axvspan(25, 45, color="#f2f2f2", zorder=0)
        ax.set_xlabel("Time (s)")
        ax.set_xlim(5, 70)
    axs[0].set_ylabel(r"Mean $|\rho_r - 0.70|$ (edge+fog)")
    axs[1].set_ylabel(r"Mean $f/f_{\max}$ (edge+fog)")
    axs[1].set_ylim(0.55, 0.72)
    axs[1].legend(frameon=False, fontsize=6, ncol=2, loc="lower center")
    letter(axs[0], "(a)")
    letter(axs[1], "(b)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_pid.pdf")
    plt.close(fig)

    # Fig. F: learning curves
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.1))
    ep = np.array([c["episode"] for c in pc])
    k = 10
    axs[0].plot(ep, mr, color="#c9c9c9", lw=0.8, label="per episode")
    axs[0].plot(ep[k - 1:], np.convolve(mr, np.ones(k) / k, mode="valid"), color="#257de0", lw=1.6,
                label=f"{k}-episode mean")
    axs[0].set_xlabel("PPO training episode")
    axs[0].set_ylabel("Mean reward per decision")
    axs[0].legend(frameon=False)
    letter(axs[0], "(a)")
    de = [c["episode"] for c in dc]
    axs[1].plot(de, [c["dmr_pct"] for c in dc], color="#ee7fac", marker="P", lw=1.2, label="DQN: DMR (%)")
    ax2 = axs[1]
    ax2.set_xlabel("DQN training episode")
    ax2.set_ylabel("Training-episode DMR (%)")
    letter(axs[1], "(b)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_learning.pdf")
    plt.close(fig)

    # Fig. G: ablation + dwell
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3))
    names = ["Full DWDA"] + [n for n, _ in ABLATIONS]
    short = ["Full", "w/o S1", "w/o S2", "w/o S3", "w/o S4-5", "w/o S6", "w/o S7"]
    y = [dig["ablation"][n]["dmr_pct"]["mean"] for n in names]
    e = [dig["ablation"][n]["dmr_pct"]["ci95"] for n in names]
    cols = ["#257de0"] + ["#8fb8ec"] * 6
    axs[0].bar(np.arange(7), y, yerr=e, color=cols, width=0.65, capsize=2, edgecolor="white")
    axs[0].set_xticks(np.arange(7))
    axs[0].set_xticklabels(short, rotation=30, ha="right")
    axs[0].set_ylabel("Deadline miss ratio (%)")
    axs[0].grid(axis="x", visible=False)
    letter(axs[0], "(a)")
    dws = [1, 2, 4, 8, 16]
    for a in ("DWDA", "EDF Global", "DQN Scheduler", "Traditional SCADA"):
        st = STYLE[a]
        axs[1].plot(dws, [dig["dwell"][f"{float(d)}"][a]["dmr_pct"] for d in dws], color=st["c"], marker=st["m"],
                    label=a)
    axs[1].set_xscale("log", base=2)
    axs[1].set_xticks(dws)
    axs[1].set_xticklabels([str(d) for d in dws])
    axs[1].set_xlabel("Hot-spot dwell time (s)")
    axs[1].set_ylabel("Deadline miss ratio (%)")
    axs[1].legend(frameon=False, fontsize=6, loc="center right", bbox_to_anchor=(1.0, 0.62))
    letter(axs[1], "(b)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_ablation.pdf")
    plt.close(fig)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
