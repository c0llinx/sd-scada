#!/usr/bin/env python3
"""Run every experiment of the revised DWDA manuscript (IoT-67251-2026).

Each stage writes its own JSON file to data/results_dwda_revision/ and is skipped if
the file exists, so the pipeline can be resumed.  Usage:

    .venv/bin/python scripts/run_dwda_revision.py [--workers 20] [--only stage1,stage2]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.simulation import dwda_eval as D  # noqa: E402

OUT = ROOT / "data" / "results_dwda_revision"
ALGS = list(D.ALGORITHMS)
BASELINES = [a for a in ALGS if a not in ("DWDA", "DWDA-RL")]
MAIN_SEEDS = list(range(1000, 1030))
ABLATIONS = [
    ("w/o S1 (persistence forecast)", {"pred": False}),
    ("w/o S2 (static partition)", {"dynpart": False}),
    ("w/o S3 (no candidate filter)", {"filter": False}),
    ("w/o S4-5 (latency-greedy)", {"nsga": False}),
    ("w/o S6 (no hysteresis)", {"hyst": False}),
    ("w/o S7 (ondemand governor)", {"pid": False}),
]

_M: Dict[str, Any] = {}


def _init(paths: Dict[str, str]) -> None:
    torch.set_num_threads(1)
    if paths.get("lstm"):
        net = D.LSTMNet()
        net.load_state_dict(torch.load(paths["lstm"]))
        net.eval()
        _M["lstm"] = net
    if paths.get("ppo") and os.path.exists(paths["ppo"]):
        p = D.PPOPolicy()
        p.load_state_dict(torch.load(paths["ppo"]))
        p.eval()
        _M["ppo"] = p
    if paths.get("dqn") and os.path.exists(paths["dqn"]):
        q = D.QNet()
        q.load_state_dict(torch.load(paths["dqn"]))
        q.eval()
        _M["dqn"] = q


def _work(job: Tuple[str, Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    tag, kw = job
    cfg = D.RunConfig(**kw)
    res = D.run_trial(cfg, lstm=_M.get("lstm"), ppo=_M.get("ppo"), qnet=_M.get("dqn"))
    return tag, res


def run_jobs(jobs: List[Tuple[str, Dict[str, Any]]], workers: int, paths: Dict[str, str]) -> Dict[str, List[Dict]]:
    out: Dict[str, List[Dict]] = {}
    t0 = time.time()
    # longest jobs first (DWDA runs and large N)
    jobs = sorted(jobs, key=lambda j: -(j[1].get("n_nodes", 16) * (10 if j[1]["algorithm"].startswith("DWDA") else 1)
                                        * j[1].get("duration_s", 70)))
    with mp.Pool(workers, initializer=_init, initargs=(paths,)) as pool:
        for i, (tag, res) in enumerate(pool.imap_unordered(_work, jobs, chunksize=1), 1):
            out.setdefault(tag, []).append(res)
            if i % 50 == 0 or i == len(jobs):
                print(f"    {i}/{len(jobs)} jobs, {time.time() - t0:.0f}s", flush=True)
    for v in out.values():
        v.sort(key=lambda r: r["seed"])
    return out


SCALAR = ["lat_mean_us", "lat_p50_us", "lat_p95_us", "lat_p99_us", "lat_p999_us", "dmr_pct", "crit_dmr_pct",
          "offered_tps", "throughput_tps", "energy_kj", "avg_power_w", "energy_per_task_mj",
          "dyn_energy_per_task_mj", "jain", "dispatch_us_mean", "dispatch_us_p99", "pipeline_us_mean",
          "pipeline_us_p99", "migrations_per_min", "spills", "safety_violations", "pred_rmse", "persist_rmse",
          "lstm_fallback_rate", "lstm_cost_us"]


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    tc = float(stats.t.ppf(0.975, max(1, n - 1)))
    out: Dict[str, Any] = {"n": n}
    for k in SCALAR:
        v = np.array([r[k] for r in rows if k in r and r[k] is not None], dtype=float)
        if len(v) == 0:
            continue
        sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        out[k] = {"mean": float(np.mean(v)), "sd": sd, "ci95": tc * sd / math.sqrt(len(v)) if len(v) > 1 else 0.0}
    out["type_dmr_pct"] = np.mean([r["type_dmr_pct"] for r in rows], axis=0).tolist()
    out["stage_us_mean"] = np.mean([r["stage_us_mean"] for r in rows], axis=0).tolist()
    return out


def paired(ref: List[Dict], other: List[Dict], key: str) -> Dict[str, float]:
    a = np.array([r[key] for r in ref])
    b = np.array([r[key] for r in other])
    d = b - a
    n = len(d)
    sd = float(np.std(d, ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
    t, p = stats.ttest_rel(b, a)
    try:
        _, pw = stats.wilcoxon(b, a)
    except ValueError:
        pw = 1.0
    return {"diff": float(d.mean()), "lo": float(d.mean() - half), "hi": float(d.mean() + half),
            "p_t": float(p), "p_w": float(pw), "dz": float(d.mean() / sd) if sd > 0 else float("inf"),
            "wins": int(np.sum(d > 0)), "n": n}


def holm(ps: List[float]) -> List[float]:
    m = len(ps)
    order = np.argsort(ps)
    adj = np.zeros(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (m - r)))
        adj[i] = run
    return adj.tolist()


def save(name: str, obj: Any) -> None:
    with open(OUT / name, "w") as f:
        json.dump(obj, f)


def exists(name: str) -> bool:
    return (OUT / name).exists()


def base_kw(alg: str, seed: int, **kw) -> Dict[str, Any]:
    d = dict(algorithm=alg, seed=seed, duration_s=70.0, warmup_s=10.0)
    d.update(kw)
    return d


# ---------------------------------------------------------------------------- stages

def stage_train(paths):
    if not exists("lstm_info.json"):
        print("[train] LSTM: collecting telemetry on seeds 6000-6019")
        tr = D.collect_telemetry(list(range(6000, 6020)))
        _, info = D.pretrain_lstm(tr, epochs=12, out_path=paths["lstm"])
        save("lstm_info.json", info)
        print("   ", info["val_mse"][-1], "persistence", info["persist_val_mse"])
    if not exists("dqn_info.json"):
        print("[train] DQN on seeds 7000-7019")
        q, info = D.train_dqn(list(range(7000, 7020)), episodes=40, duration_s=20.0)
        torch.save(q.state_dict(), paths["dqn"])
        save("dqn_info.json", info)
    if not exists("ppo_info.json"):
        print("[train] PPO on seeds 8000-8029")
        net = D.LSTMNet()
        net.load_state_dict(torch.load(paths["lstm"]))
        net.eval()
        t0 = time.time()
        pol, info = D.train_ppo(net, list(range(8000, 8030)), episodes=160, duration_s=12.0)
        torch.save(pol.state_dict(), paths["ppo"])
        info["wall_s"] = time.time() - t0
        save("ppo_info.json", info)


def stage_main(workers, paths):
    if exists("main.json"):
        return
    jobs = []
    for a in ALGS:
        for s in MAIN_SEEDS:
            jobs.append((f"main::{a}", base_kw(a, s, collect=(s == MAIN_SEEDS[0]))))
        for s in MAIN_SEEDS[:10]:
            jobs.append((f"stateless::{a}", base_kw(a, s, stateful=False)))
    for mult in (0.5, 0.75, 1.25, 1.5, 1.75, 2.0):
        seeds = MAIN_SEEDS if mult == 2.0 else MAIN_SEEDS[:10]
        for a in ALGS:
            for s in seeds:
                jobs.append((f"load::{mult}::{a}", base_kw(a, s, load=mult)))
    for name, ab in ABLATIONS:
        for s in MAIN_SEEDS:
            jobs.append((f"ablation::{name}", base_kw("DWDA", s, ablation=ab)))
    print(f"[main] {len(jobs)} jobs")
    res = run_jobs(jobs, workers, paths)
    samples = {}
    for a in ALGS:
        for r in res[f"main::{a}"]:
            if "samples" in r:
                samples[a] = r.pop("samples")
    save("samples_main.json", samples)
    save("main.json", res)


def stage_extra(workers, paths):
    if exists("extra.json"):
        return
    jobs = []
    for dwell in (1.0, 2.0, 8.0, 16.0):
        for a in ("DWDA", "EDF Global", "DQN Scheduler", "Traditional SCADA"):
            for s in MAIN_SEEDS[:10]:
                jobs.append((f"dwell::{dwell}::{a}", base_kw(a, s, dwell_s=dwell)))
    for scen in ("Robotic Arm", "Smart Grid", "AMR Fleet"):
        for a in ALGS:
            for s in range(3000, 3015):
                jobs.append((f"scen::{scen}::{a}", base_kw(a, s, scenario=scen)))
    for n in (8, 64):
        for a in ALGS:
            for s in range(2000, 2008):
                jobs.append((f"scale::{n}::{a}", base_kw(a, s, n_nodes=n, duration_s=30.0, warmup_s=5.0)))
    for n in (256, 500):
        for a in ALGS:
            for s in range(2000, 2003):
                jobs.append((f"scale::{n}::{a}", base_kw(a, s, n_nodes=n, duration_s=12.0, warmup_s=2.0)))
    prof = [(25.0, 1.8), (45.0, 1.0)]
    for var in ("pid", "pid_noaw", "pi", "p", "none"):
        for s in MAIN_SEEDS[:10]:
            jobs.append((f"pid::{var}", base_kw("DWDA", s, pid_variant=var, load_profile=prof)))
    for g in ((0.25, 0.05, 0.025), (1.0, 0.2, 0.1)):
        for s in MAIN_SEEDS[:10]:
            jobs.append((f"pidgain::{g}", base_kw("DWDA", s, pid_gains=g, load_profile=prof)))
    for s in MAIN_SEEDS[:10]:
        jobs.append(("pid::edf", base_kw("EDF Global", s, load_profile=prof)))
    print(f"[extra] {len(jobs)} jobs")
    res = run_jobs(jobs, workers, paths)
    save("extra.json", res)


def stage_timing(paths):
    """Sequential (single process) timing of the DWDA control loop and per-task dispatch at each scale."""
    if exists("timing.json"):
        return
    _init(paths)
    out = {}
    for n in (8, 16, 64, 256, 500):
        out[n] = {}
        for a in ALGS:
            dur = 12.0 if n >= 256 else 20.0
            cfg = D.RunConfig(a, 4000, n_nodes=n, duration_s=dur, warmup_s=2.0)
            r = D.run_trial(cfg, lstm=_M.get("lstm"), ppo=_M.get("ppo"), qnet=_M.get("dqn"))
            out[n][a] = {k: r[k] for k in ("dispatch_us_mean", "dispatch_us_p99", "pipeline_us_mean",
                                          "pipeline_us_p99", "stage_us_mean", "offered_tps", "n_switches",
                                          "n_devices", "n_zones", "n_nodes")}
            if a.startswith("DWDA"):
                out[n][a]["lstm_cost_us"] = r.get("lstm_cost_us")
                out[n][a]["lstm_fallback_rate"] = r.get("lstm_fallback_rate")
            print(f"   N={n:3d} {a:18s} pipe={r['pipeline_us_mean'] / 1e3:8.2f} ms dispatch={r['dispatch_us_mean']:6.2f} us")
    save("timing.json", out)


def stage_nsga(paths):
    if exists("nsga.json"):
        return
    _init(paths)
    cfg = D.RunConfig("DWDA", 1000, duration_s=40.0, warmup_s=10.0, capture_subproblems=True)
    sim = D.Sim(cfg, lstm=_M["lstm"])
    sim.run()
    sps = sim.subproblems[:: max(1, len(sim.subproblems) // 40)][:40]
    rows = []
    sens = {}
    rule = {"knee": [], "equal": [], "lat_greedy": [], "true_min_f1": []}
    for idx, sp in enumerate(sps):
        sizes = [len(f) for f in sp.feas]
        tot = int(np.prod(sizes))
        if tot > 300000:
            continue
        X = np.array(list(itertools.product(*sp.feas)), dtype=np.int64)
        O = D.evaluate(sp, X)
        f0 = D.nd_sort(O)[0]
        TF = O[f0]
        ideal, nadir = TF.min(axis=0), TF.max(axis=0)
        span = np.maximum(nadir - ideal, 1e-9)
        norm = lambda A: (A - ideal) / span  # noqa: E731
        ref = np.full(4, 1.1)
        rng = np.random.default_rng(idx)
        hv_true = D.hypervolume_mc(norm(TF), ref, rng, np.zeros(4), 40000)
        for pop, gen in ((20, 10), (20, 30), (40, 10), (40, 30), (40, 60), (80, 30), (80, 60)):
            hvr, igd, tms, cover = [], [], [], []
            for rep in range(5):
                r2 = np.random.default_rng(1000 * idx + rep)
                t0 = time.perf_counter()
                FX, FO, _ = D.nsga2(sp, pop, gen, r2)
                tms.append((time.perf_counter() - t0) * 1e3)
                hv = D.hypervolume_mc(norm(FO), ref, np.random.default_rng(idx), np.zeros(4), 40000)
                hvr.append(hv / max(hv_true, 1e-12))
                dists = np.min(np.linalg.norm(norm(TF)[:, None, :] - norm(FO)[None, :, :], axis=2), axis=1)
                igd.append(float(dists.mean()))
                found = {tuple(x) for x in FX}
                cover.append(np.mean([tuple(x) in found for x in X[f0]]))
            sens.setdefault(f"{pop}x{gen}", []).append(
                {"hv_ratio": float(np.mean(hvr)), "igd": float(np.mean(igd)), "ms": float(np.mean(tms)),
                 "coverage": float(np.mean(cover))})
        # selection rules on the true front versus the default NSGA-II (40x30)
        FX, FO, _ = D.nsga2(sp, 40, 30, np.random.default_rng(idx))
        kn = FO[D.knee_point(FO)]
        nf = (FO - FO.min(0)) / np.maximum(FO.max(0) - FO.min(0), 1e-12)
        eq = FO[int(np.argmin(nf.sum(1)))]
        lg = FO[int(np.argmin(FO[:, 0]))]
        rule["knee"].append(kn.tolist())
        rule["equal"].append(eq.tolist())
        rule["lat_greedy"].append(lg.tolist())
        rule["true_min_f1"].append(float(TF[:, 0].min()))
        rows.append({"space": tot, "true_front": int(len(f0)), "hv_true": hv_true})
    # convergence history on one representative instance
    sp = sps[len(sps) // 2]
    X = np.array(list(itertools.product(*sp.feas)), dtype=np.int64)
    O = D.evaluate(sp, X)
    TF = O[D.nd_sort(O)[0]]
    ideal, span = TF.min(0), np.maximum(TF.max(0) - TF.min(0), 1e-9)
    hv_true = D.hypervolume_mc((TF - ideal) / span, np.full(4, 1.1), np.random.default_rng(0), np.zeros(4), 40000)
    conv = {}
    for pop in (20, 40, 80):
        curves = []
        for rep in range(5):
            _, _, info = D.nsga2(sp, pop, 60, np.random.default_rng(rep), track=True)
            curves.append([D.hypervolume_mc((F - ideal) / span, np.full(4, 1.1), np.random.default_rng(0),
                                            np.zeros(4), 20000) / hv_true for F in info["history"]])
        conv[pop] = np.mean(curves, axis=0).tolist()
    save("nsga.json", {"instances": rows, "sensitivity": sens, "rules": rule, "convergence": conv,
                       "n_instances": len(rows)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    paths = {"lstm": str(OUT / "lstm.pt"), "ppo": str(OUT / "ppo.pt"), "dqn": str(OUT / "dqn.pt")}
    only = set(filter(None, args.only.split(",")))
    t0 = time.time()
    for name, fn in (("train", lambda: stage_train(paths)), ("main", lambda: stage_main(args.workers, paths)),
                     ("extra", lambda: stage_extra(args.workers, paths)), ("nsga", lambda: stage_nsga(paths)),
                     ("timing", lambda: stage_timing(paths))):
        if only and name not in only:
            continue
        print(f"== stage {name} ({time.time() - t0:.0f}s)", flush=True)
        fn()
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
