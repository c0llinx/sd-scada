#!/usr/bin/env python3
"""LaTeX tables for the revised DWDA manuscript, generated from digest.json.

Each table body is written to Review/DWDA_Revision/tables/<name>.tex and is \\input
by main.tex and by the response letter, so the two documents cannot disagree.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIG = json.load(open(ROOT / "data" / "results_dwda_revision" / "digest.json"))
OUT = ROOT / "Review" / "DWDA_Revision" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

ALGS = ["DWDA", "DWDA-RL", "EDF Global", "Least Loaded", "K8s HPA", "DQN Scheduler", "Round Robin",
        "Static Partition", "Traditional SCADA"]
BASE = [a for a in ALGS if not a.startswith("DWDA")]
SHORT = {"Traditional SCADA": "Trad.\\ SCADA", "Static Partition": "Static Part.", "DQN Scheduler": "DQN Sched."}


def nm(a):
    return SHORT.get(a, a)


def pv(p):
    if p < 1e-300:
        return "$<10^{-300}$"
    if p >= 0.01:
        return f"{p:.2f}"
    e = int(math.floor(math.log10(p)))
    return f"${p / 10 ** e:.1f}\\!\\times\\!10^{{{e}}}$"


def best(vals, lower=True):
    v = [x for x in vals]
    return min(v) if lower else max(v)


def write(name, body):
    (OUT / f"{name}.tex").write_text(body)


# ---------------- main results (nominal)
m = DIG["main"]
cols = ["lat_mean_us", "lat_p50_us", "lat_p99_us", "lat_p999_us", "dmr_pct", "crit_dmr_pct", "avg_power_w"]
bests = {c: min(m[a][c]["mean"] for a in ALGS) for c in cols}
rows = []
for a in ALGS:
    cells = []
    for c in cols:
        v = m[a][c]["mean"]
        ci = m[a][c]["ci95"]
        fmt = "{:.2f}" if c in ("dmr_pct", "crit_dmr_pct") else "{:.1f}" if c == "avg_power_w" else "{:.0f}"
        s = fmt.format(v)
        if c in ("lat_mean_us", "lat_p99_us", "dmr_pct"):
            s += ("$\\pm${:.2f}" if c == "dmr_pct" else "$\\pm${:.0f}").format(ci)
        if abs(v - bests[c]) < 1e-9:
            s = f"\\textbf{{{s}}}"
        cells.append(s)
    rows.append(f"{nm(a)} & " + " & ".join(cells) + " \\\\")
write("tab_main", "\n".join(rows) + "\n")

# ---------------- paired statistics vs DWDA
st = DIG["stats"]
rows = []
for b in BASE + ["DWDA-RL"]:
    L = st["lat_mean_us"][b]
    P = st["lat_p99_us"][b]
    D = st["dmr_pct"][b]
    C = st["crit_dmr_pct"][b]
    ph = D.get("p_t_holm", D["p_t"])
    rows.append(f"{nm(b)} & {L['diff']:+.1f} [{L['lo']:+.1f}, {L['hi']:+.1f}] & {P['diff']:+.0f} [{P['lo']:+.0f}, {P['hi']:+.0f}] & "
                f"{D['diff']:+.2f} [{D['lo']:+.2f}, {D['hi']:+.2f}] & {C['diff']:+.2f} & {pv(ph)} & {D['dz']:.1f} & {D['wins']}/30 \\\\")
write("tab_stats", "\n".join(rows) + "\n")

# ---------------- ablation
ab = DIG["ablation"]
abs_ = DIG["ablation_stats"]
full = ab["Full DWDA"]
abl_names = [k for k in ab if k != "Full DWDA"]
_ps = [abs_[k]["dmr_pct"]["p_t"] for k in abl_names]
_m = len(_ps)
_order = sorted(range(_m), key=lambda i: _ps[i])
_adj, _run = [0.0] * _m, 0.0
for _r, _i in enumerate(_order):
    _run = max(_run, min(1.0, _ps[_i] * (_m - _r)))
    _adj[_i] = _run
HOLM_ABL = dict(zip(abl_names, _adj))
rows = [f"Full DWDA & {full['lat_mean_us']['mean']:.0f} & {full['lat_p99_us']['mean']:.0f} & {full['dmr_pct']['mean']:.2f} & "
        f"{full['crit_dmr_pct']['mean']:.2f} & {full['energy_kj']['mean']:.2f} & {full['migrations_per_min']['mean']:.0f} & -- \\\\",
        "\\midrule"]
for name in [k for k in ab if k != "Full DWDA"]:
    s = ab[name]
    d = abs_[name]["dmr_pct"]
    sig = "yes" if HOLM_ABL[name] < 0.05 else "no"
    rows.append(f"{name} & {s['lat_mean_us']['mean']:.0f} & {s['lat_p99_us']['mean']:.0f} & {s['dmr_pct']['mean']:.2f} "
                f"({d['diff']:+.2f}) & {s['crit_dmr_pct']['mean']:.2f} & {s['energy_kj']['mean']:.2f} & "
                f"{s['migrations_per_min']['mean']:.0f} & {sig} \\\\")
write("tab_ablation", "\n".join(rows) + "\n")

# ---------------- NSGA-II validation
sens = DIG["nsga"]["sens"]
rows = []
for k in ["20x10", "20x30", "40x10", "40x30", "40x60", "80x30", "80x60"]:
    s = sens[k]
    p, g = k.split("x")
    tag = " (default)" if k == "40x30" else ""
    rows.append(f"{p} & {g}{tag} & {s['hv_ratio']:.3f} & {s['hv_ratio_min']:.3f} & {s['igd']:.3f} & {100 * s['coverage']:.1f} & {s['ms']:.1f} \\\\")
write("tab_nsga", "\n".join(rows) + "\n")

# ---------------- PID step test
pid = DIG["pid"]
lab = [("pid", "PID (proposed)"), ("pid_noaw", "PID w/o anti-windup"), ("pi", "PI"), ("p", "P"),
       ("none", "ondemand (no Stage-7 feedback)")]
rows = []
for k, l in lab:
    s = pid[k]
    rows.append(f"{l} & {s['track_err_before']:.3f} & {s['track_err_surge']:.3f} & {s['track_err_after']:.3f} & "
                f"{s['dmr_before']:.2f} & {s['dmr_surge']:.2f} & {s['dmr_after']:.2f} & {s['energy_kj']:.2f} \\\\")
s = pid["edf"]
rows.append("\\midrule")
rows.append(f"EDF Global (reference) & {s['track_err_before']:.3f} & {s['track_err_surge']:.3f} & {s['track_err_after']:.3f} & "
            f"{s['dmr_before']:.2f} & {s['dmr_surge']:.2f} & {s['dmr_after']:.2f} & {s['energy_kj']:.2f} \\\\")
write("tab_pid", "\n".join(rows) + "\n")

# ---------------- scalability
sc = DIG["scale"]
tm = DIG["timing"]
rows = []
for n in ["8", "16", "64", "256", "500"]:
    d = sc[n]["DWDA"]
    t = tm[n]["DWDA"]
    stg = t["stage_us_mean"]
    best_b = min(BASE, key=lambda b: sc[n][b]["dmr_pct"])
    rows.append(f"{n} & {d['n_switches']} & {d['n_devices']} & {d['n_zones']} & {d['offered_tps']:.0f} & "
                f"{t['pipeline_us_mean'] / 1e3:.1f} & {stg[1] / 1e3:.1f} & {stg[3] / 1e3:.1f} & "
                f"{d['dmr_pct']:.2f} & {sc[n][best_b]['dmr_pct']:.2f} ({nm(best_b)}) & {d['n_seeds']} \\\\")
write("tab_scale", "\n".join(rows) + "\n")

# ---------------- cross-scenario
scn = DIG["scen"]
order = ["Robotic Arm", "Smart Grid", "AMR Fleet", "Mixed CPS"]
rows = []
for a in ALGS:
    cells = []
    ranks = []
    for s in order:
        v = scn[s][a]
        bp = min(scn[s][x]["lat_p99_us"] for x in ALGS)
        bd = min(scn[s][x]["dmr_pct"] for x in ALGS)
        p = f"{v['lat_p99_us']:.0f}"
        d = f"{v['dmr_pct']:.2f}"
        if abs(v["lat_p99_us"] - bp) < 1e-9:
            p = f"\\textbf{{{p}}}"
        if abs(v["dmr_pct"] - bd) < 1e-9:
            d = f"\\textbf{{{d}}}"
        cells += [p, d]
        ranks.append(v["rank_dmr"])
    rows.append(f"{nm(a)} & " + " & ".join(cells) + f" & {sum(ranks) / len(ranks):.1f} \\\\")
write("tab_scen", "\n".join(rows) + "\n")
print("tables written to", OUT)
