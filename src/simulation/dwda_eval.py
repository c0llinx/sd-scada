# Copyright 2026 SD-SCADA Authors
# Licensed under the Apache License, Version 2.0

"""Discrete-event evaluation of DWDA for the revision of IoT-67251-2026.

Design rules (each is stated in Section IV-A of the revised manuscript):

* Every scheduler runs on identical physics: the same topology, network delays,
  TSN class waits (a function of the SIL class only), background interference,
  execution-time model and telemetry staleness.  No quantity of the plant model
  depends on the name of the algorithm.
* Common random numbers: the arrival trace, the background-load trace and every
  per-task random draw are generated from the seed before the run, so all
  schedulers see exactly the same workload and paired tests are valid.
* The Stage-1 predictor only sees past telemetry.
* An ablation replaces one stage by the simplest neutral alternative.
* Learned components (DQN baseline, PPO weight agent, LSTM) are trained on seeds
  that are disjoint from the evaluation seeds and are frozen during evaluation.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import simpy
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Workload and platform constants
# ---------------------------------------------------------------------------

TASK_TYPES = ("Sense", "Process", "Actuate", "Monitor", "Control")
# work_us: mean execution time on an edge core at f_max (manuscript Sec. IV-A)
# deadline_us: end-to-end deadline (sensing to actuation)
TASK_SPECS: Dict[str, Dict[str, Any]] = {
    "Sense":   dict(work_us=56.9,  cv=0.30, deadline_us=450.0,  sil=3, data_kb=4.0,  state_kb=0.0,  gpu=1.00),
    "Process": dict(work_us=291.1, cv=0.35, deadline_us=1020.0, sil=2, data_kb=24.0, state_kb=32.0, gpu=1.75),
    "Actuate": dict(work_us=132.9, cv=0.30, deadline_us=520.0,  sil=4, data_kb=2.0,  state_kb=12.0, gpu=1.00),
    "Monitor": dict(work_us=37.8,  cv=0.30, deadline_us=1200.0, sil=1, data_kb=14.0, state_kb=0.0,  gpu=1.00),
    "Control": dict(work_us=452.9, cv=0.30, deadline_us=940.0,  sil=4, data_kb=6.0,  state_kb=24.0, gpu=1.22),
}
N_TYPES = len(TASK_TYPES)
SPEC_ARR = {
    k: np.array([TASK_SPECS[t][k] for t in TASK_TYPES], dtype=np.float64)
    for k in ("work_us", "cv", "deadline_us", "sil", "data_kb", "state_kb", "gpu")
}

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "Robotic Arm": dict(exec_scale=0.72, deadline_scale=0.80, rate_hz=180.0, weights=(0.28, 0.16, 0.26, 0.10, 0.20)),
    "Smart Grid":  dict(exec_scale=0.86, deadline_scale=0.92, rate_hz=162.0, weights=(0.30, 0.18, 0.18, 0.16, 0.18)),
    "AMR Fleet":   dict(exec_scale=0.93, deadline_scale=0.96, rate_hz=156.0, weights=(0.22, 0.28, 0.18, 0.14, 0.18)),
    "Mixed CPS":   dict(exec_scale=1.00, deadline_scale=1.00, rate_hz=165.0, weights=(0.26, 0.20, 0.20, 0.16, 0.18)),
}

TIERS = {
    #           cores, speed, idle W, peak W, gpu
    "edge":  dict(cores=4,  speed=1.00, idle=4.0,  peak=12.0, gpu=False),
    "fog":   dict(cores=8,  speed=1.32, idle=12.0, peak=45.0, gpu=True),
    "cloud": dict(cores=16, speed=1.55, idle=60.0, peak=180.0, gpu=True),
}
DVFS = np.array([0.6, 0.7, 0.8, 0.9, 1.0])  # fraction of f_max
DEFAULT_LEVEL = 3
TEL_DT_S = 0.1          # telemetry period
BG_SERVICE_US = 80.0    # mean service time of a background job on an edge core at f_max
SENSE_MEAN, ACT_MEAN = 12.5, 9.0
RHO_HI = 0.85           # spill-over threshold of the DWDA fast path
ALGORITHMS = ("DWDA", "DWDA-RL", "EDF Global", "Least Loaded", "K8s HPA",
              "DQN Scheduler", "Round Robin", "Static Partition", "Traditional SCADA")


# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------

@dataclass
class Topology:
    n: int
    tier: List[str]
    zone: np.ndarray
    switch: np.ndarray
    cores: np.ndarray
    speed: np.ndarray
    idle_w: np.ndarray
    peak_w: np.ndarray
    gpu: np.ndarray
    delay: np.ndarray       # one-way propagation + switching delay (us)
    hops: np.ndarray
    bw: np.ndarray          # Mbps
    affinity: np.ndarray    # communication-affinity weights for partitioning
    n_zones: int
    zone_edges: List[List[int]]
    zone_fog: List[int]
    edge_idx: List[int]
    fog_idx: List[int]
    cloud_idx: List[int]
    n_switches: int
    n_devices: int
    device_zone: np.ndarray
    device_edge: np.ndarray
    zone_devices: List[np.ndarray]


def build_topology(n: int) -> Topology:
    n_cloud = max(1, n // 16)
    n_fog = max(1, (3 * n) // 16)
    n_edge = n - n_fog - n_cloud
    n_zones = max(2, n_edge // 3)
    tier = ["edge"] * n_edge + ["fog"] * n_fog + ["cloud"] * n_cloud
    zone = np.zeros(n, dtype=np.int64)
    switch = np.zeros(n, dtype=np.int64)
    for i in range(n_edge):
        zone[i] = (i * n_zones) // n_edge
        switch[i] = i // 2                       # one access switch per two edge nodes
    n_access = int(math.ceil(n_edge / 2))
    for j in range(n_fog):
        zone[n_edge + j] = j % n_zones
        switch[n_edge + j] = n_access + (j % n_zones)
    for j in range(n_cloud):
        zone[n_edge + n_fog + j] = j % n_zones
        switch[n_edge + n_fog + j] = -1
    n_core = max(2, int(math.ceil(n_zones / 8)))
    n_switches = n_access + n_zones + n_core

    cores = np.array([TIERS[t]["cores"] for t in tier], dtype=np.float64)
    speed = np.array([TIERS[t]["speed"] for t in tier], dtype=np.float64)
    idle_w = np.array([TIERS[t]["idle"] for t in tier], dtype=np.float64)
    peak_w = np.array([TIERS[t]["peak"] for t in tier], dtype=np.float64)
    gpu = np.array([TIERS[t]["gpu"] for t in tier], dtype=bool)

    delay = np.zeros((n, n))
    hops = np.zeros((n, n), dtype=np.int64)
    bw = np.zeros((n, n))
    is_edge = np.array([t == "edge" for t in tier])
    is_fog = np.array([t == "fog" for t in tier])
    is_cloud = np.array([t == "cloud" for t in tier])
    same_zone = zone[:, None] == zone[None, :]
    same_sw = (switch[:, None] == switch[None, :]) & is_edge[:, None] & is_edge[None, :]
    cl = is_cloud[:, None] | is_cloud[None, :]
    fg = (is_fog[:, None] | is_fog[None, :]) & ~cl
    ee = ~cl & ~fg
    # (hops, one-way delay us, bandwidth Mbps)
    def put(mask, h, d, b):
        hops[mask], delay[mask], bw[mask] = h, d, b
    put(ee & same_sw, 1, 18.0, 2500.0)
    put(ee & ~same_sw & same_zone, 2, 38.0, 1000.0)
    put(ee & ~same_zone, 4, 145.0, 1000.0)
    put(fg & same_zone, 2, 46.0, 2500.0)
    put(fg & ~same_zone, 4, 155.0, 1000.0)
    put(cl, 6, 560.0, 1000.0)
    np.fill_diagonal(hops, 0)
    np.fill_diagonal(delay, 6.0)
    np.fill_diagonal(bw, 10000.0)

    affinity = np.where(same_zone, 2.8, 0.35) * (100.0 / np.maximum(delay, 1.0))
    np.fill_diagonal(affinity, 0.0)
    affinity[is_cloud, :] *= 0.2
    affinity[:, is_cloud] *= 0.2

    edge_idx = [i for i in range(n) if tier[i] == "edge"]
    fog_idx = [i for i in range(n) if tier[i] == "fog"]
    cloud_idx = [i for i in range(n) if tier[i] == "cloud"]
    zone_edges = [[i for i in edge_idx if zone[i] == z] for z in range(n_zones)]
    zone_fog = [fog_idx[z % len(fog_idx)] for z in range(n_zones)]

    dev_per_edge = 40
    n_devices = dev_per_edge * n_edge
    device_edge = np.repeat(np.array(edge_idx), dev_per_edge)
    device_zone = zone[device_edge]
    zone_devices = [np.where(device_zone == z)[0] for z in range(n_zones)]
    return Topology(n, tier, zone, switch, cores, speed, idle_w, peak_w, gpu, delay, hops, bw,
                    affinity, n_zones, zone_edges, zone_fog, edge_idx, fog_idx, cloud_idx,
                    n_switches, n_devices, device_zone, device_edge, zone_devices)


# ---------------------------------------------------------------------------
# Exogenous workload: background load and task arrivals (common random numbers)
# ---------------------------------------------------------------------------

@dataclass
class Workload:
    bg: np.ndarray            # [steps, n] background demand at f_max
    hot: np.ndarray           # [steps, zones] bool
    surge: np.ndarray         # [steps, zones] bool
    t_us: np.ndarray          # arrival times
    zone: np.ndarray
    device: np.ndarray
    ttype: np.ndarray
    work_us: np.ndarray
    sense_us: np.ndarray
    act_us: np.ndarray
    jit_up: np.ndarray
    jit_dn: np.ndarray
    u_bg: np.ndarray
    e_bg: np.ndarray
    u_tas: np.ndarray
    deadline_us: np.ndarray


def make_workload(topo: Topology, seed: int, scenario: str, load: float, duration_s: float,
                  load_profile: Optional[List[Tuple[float, float]]] = None, dwell_s: float = 4.0) -> Workload:
    """Generate the background trace and the task arrivals for one seed.

    load_profile: optional [(t_start_s, multiplier), ...] step profile applied on top of `load`.
    """
    rng = np.random.default_rng([seed, 17])
    scen = SCENARIOS[scenario]
    n, z_cnt = topo.n, topo.n_zones
    steps = int(math.ceil(duration_s / TEL_DT_S)) + 2
    ts = np.arange(steps) * TEL_DT_S

    def mult_at(t: np.ndarray) -> np.ndarray:
        m = np.full_like(t, load, dtype=np.float64)
        if load_profile:
            for t0, mu in load_profile:
                m = np.where(t >= t0, load * mu, m)
        return m

    lm = mult_at(ts)
    # Hot zones rotate: a quarter of the zones is hot at any time; each hot phase lasts dwell_s.
    hot = np.zeros((steps, z_cnt), dtype=bool)
    for z in range(z_cnt):
        hot[:, z] = ((z - (ts // dwell_s).astype(int)) % 4) == 0
    # Unpredictable surges: Poisson events, ~1 per 8 s per 4 zones.
    surge = np.zeros((steps, z_cnt), dtype=bool)
    n_ev = rng.poisson(duration_s / 8.0 * z_cnt / 4.0)
    for _ in range(n_ev):
        z = int(rng.integers(0, z_cnt))
        s0 = float(rng.uniform(0, duration_s))
        d = float(rng.uniform(1.0, 2.5))
        surge[(ts >= s0) & (ts < s0 + d), z] = True

    wave = 0.5 * (1.0 + np.sin(2 * np.pi * ts / 2.0))
    offs = rng.uniform(-0.04, 0.04, size=n)
    zphase = rng.uniform(0, 2 * np.pi, size=z_cnt)
    ar = np.zeros(n)
    bg = np.zeros((steps, n))
    tier = topo.tier
    for s in range(steps):
        ar = 0.9 * ar + rng.normal(0.0, 0.025, size=n)
        lmu = min(1.4, lm[s])
        base = 0.22 + 0.06 * lm[s] + offs + 0.05 * np.sin(2 * np.pi * ts[s] / 20.0 + zphase[topo.zone])
        add = np.zeros(n)
        sec = int(ts[s] // dwell_s)
        for z in range(z_cnt):
            edges = topo.zone_edges[z]
            if hot[s, z] and edges:
                hs = edges[sec % len(edges)]
                for e in edges:
                    add[e] += (0.40 if e == hs else 0.10) * wave[s] * lmu
                add[topo.zone_fog[z]] += 0.18 * wave[s] * lmu / max(1, z_cnt // len(topo.fog_idx))
            if surge[s, z]:
                for e in edges:
                    add[e] += 0.25 * lmu
        cloud_mask = np.array([t == "cloud" for t in tier])
        add[cloud_mask] = 0.0
        bg[s] = np.clip(base + add + ar, 0.02, 0.92)

    # Arrivals by thinning: zone intensity x (1 + 1.5 hot) x (1 + 1.0 surge)
    lam0 = scen["rate_hz"] * (len(topo.edge_idx) / 12.0)
    norm = 1.0 + 1.5 / 4.0
    lam_max = lam0 * float(np.max(mult_at(np.array([0.0, duration_s]))) if not load_profile
                           else max(load * mu for _, mu in load_profile + [(0, 1.0)])) * 1.18 * 2.5 * 2.0 / norm
    t_list, z_list = [], []
    t = 0.0
    while True:
        t += float(rng.exponential(1.0 / lam_max))
        if t >= duration_s:
            break
        s = min(steps - 1, int(t / TEL_DT_S))
        weights = (1.0 + 1.5 * hot[s]) * (1.0 + 1.0 * surge[s])
        lam_t = lam0 * mult_at(np.array([t]))[0] * (1.0 + 0.18 * math.sin(2 * math.pi * t / 10.0))
        total = lam_t * float(weights.sum()) / (z_cnt * norm)
        if rng.random() < total / lam_max:
            z = int(rng.choice(z_cnt, p=weights / weights.sum()))
            t_list.append(t)
            z_list.append(z)
    m = len(t_list)
    zone_arr = np.array(z_list, dtype=np.int64)
    device = np.array([int(rng.choice(topo.zone_devices[z])) for z in z_list], dtype=np.int64)
    probs = np.array(scen["weights"]) / np.sum(scen["weights"])
    ttype = rng.choice(N_TYPES, size=m, p=probs)
    mean_w = SPEC_ARR["work_us"][ttype] * scen["exec_scale"]
    cv = SPEC_ARR["cv"][ttype]
    sig = np.sqrt(np.log1p(cv ** 2))
    work = rng.lognormal(np.log(mean_w) - 0.5 * sig ** 2, sig)
    return Workload(
        bg=bg, hot=hot, surge=surge,
        t_us=np.array(t_list) * 1e6, zone=zone_arr, device=device, ttype=ttype, work_us=work,
        sense_us=rng.uniform(10.0, 15.0, m), act_us=rng.uniform(7.0, 11.0, m),
        jit_up=np.abs(rng.normal(0.0, 1.0, m)), jit_dn=np.abs(rng.normal(0.0, 1.0, m)),
        u_bg=rng.random(m), e_bg=rng.exponential(1.0, m), u_tas=rng.random(m),
        deadline_us=SPEC_ARR["deadline_us"][ttype] * scen["deadline_scale"],
    )


# ---------------------------------------------------------------------------
# Shared physics and the shared latency estimator
# ---------------------------------------------------------------------------

def tas_wait(hops, sil, u):
    """IEEE 802.1Qbv gate wait per hop: express class for SIL>=3, best-effort otherwise."""
    lo = np.where(sil >= 3, 1.5, 7.0)
    hi = np.where(sil >= 3, 5.0, 18.0)
    return hops * (lo + (hi - lo) * u)


def bg_wait_mean(rho, sil, s_bg):
    """Mean wait caused by co-located background jobs (M/M/1 view).

    SIL>=3 tasks have priority and wait only for the residual of the job in service;
    SIL<=2 tasks queue behind the background work (FCFS M/M/1 waiting time).
    """
    rho = np.minimum(rho, 0.95)
    return np.where(sil >= 3, rho * s_bg, rho * s_bg / (1.0 - rho))


def estimate_latency(topo: Topology, ttype, src, node, demand, level, extra_queue=0.0,
                     exec_scale=1.0):
    """Analytic end-to-end latency estimate L_hat (Eq. 12 of the revised manuscript).

    All arguments may be numpy arrays that broadcast.  `demand` is utilization at f_max.
    """
    f = DVFS[level]
    sil = SPEC_ARR["sil"][ttype]
    sp = topo.speed[node] * np.where(topo.gpu[node], SPEC_ARR["gpu"][ttype], 1.0)
    ex = SPEC_ARR["work_us"][ttype] * exec_scale / (sp * f)
    rho = np.minimum(0.95, demand / f)
    s_bg = BG_SERVICE_US / (topo.speed[node] * f)
    h = topo.hops[src, node]
    d = topo.delay[src, node]
    b = topo.bw[src, node]
    tx = (SPEC_ARR["data_kb"][ttype] * 8192.0 * 1.25) / b   # up + down (down = 25 % of up)
    tas = h * np.where(sil >= 3, 3.25, 12.5) * 1.0
    return (SENSE_MEAN + ACT_MEAN + 1.55 * d + tx + tas + bg_wait_mean(rho, sil, s_bg)
            + extra_queue * ex + ex)


def estimate_zone(topo: Topology, ttype: int, z: int, nodes, demand, level, exec_scale=1.0):
    """L_hat of a class (zone z, type ttype): mean over the zone's source edge nodes."""
    src = np.array(topo.zone_edges[z])[:, None]
    nodes = np.atleast_1d(nodes)[None, :]
    return estimate_latency(topo, ttype, src, nodes, np.atleast_1d(demand)[None, :],
                            np.atleast_1d(level)[None, :], exec_scale=exec_scale).mean(axis=0)


# ---------------------------------------------------------------------------
# Stage 1: LSTM predictor (pretrained offline on disjoint seeds, frozen)
# ---------------------------------------------------------------------------

LSTM_H, LSTM_HORIZON, LSTM_FEAT = 20, 5, 3


class LSTMNet(nn.Module):
    """2-layer LSTM; the linear decoder outputs the change of demand over the next F samples
    relative to the last observation (Eq. 2 of the revised manuscript)."""

    def __init__(self, d: int = LSTM_FEAT, hidden: int = 32, layers: int = 2, horizon: int = LSTM_HORIZON):
        super().__init__()
        self.lstm = nn.LSTM(d, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x):
        out, _ = self.lstm(x)
        return torch.clamp(x[:, -1, :1] + self.head(out[:, -1, :]), 0.0, 1.0)


def collect_telemetry(seeds: List[int], duration_s: float = 70.0, n_nodes: int = 16) -> List[np.ndarray]:
    """Telemetry traces [T, n, 3] from simulator runs on training seeds (Least Loaded policy;
    the demand channel is normalised to f_max and therefore almost policy independent)."""
    out = []
    for sd in seeds:
        load = float(np.random.default_rng(sd).uniform(0.6, 1.6))
        sim = Sim(RunConfig("Least Loaded", sd, n_nodes=n_nodes, duration_s=duration_s, warmup_s=0.0,
                            load=load, keep_tel=True))
        sim.run()
        out.append(np.array(sim.tel_all, dtype=np.float32))
    return out


def pretrain_lstm(traces: List[np.ndarray], epochs: int = 12, out_path: Optional[str] = None
                  ) -> Tuple[LSTMNet, Dict[str, Any]]:
    torch.manual_seed(0)
    xs, ys = [], []
    for tr in traces:
        T = tr.shape[0]
        for s in range(LSTM_H, T - LSTM_HORIZON):
            xs.append(np.transpose(tr[s - LSTM_H:s], (1, 0, 2)))
            ys.append(tr[s:s + LSTM_HORIZON, :, 0].T)
    x = torch.from_numpy(np.concatenate(xs))
    y = torch.from_numpy(np.concatenate(ys))
    net = LSTMNet()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(x), generator=g)
    n_val = len(x) // 10
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    hist = []
    persist = float(F.mse_loss(x[val_idx][:, -1, :1].expand(-1, LSTM_HORIZON), y[val_idx]))
    for ep in range(epochs):
        perm = tr_idx[torch.randperm(len(tr_idx), generator=g)]
        for b in range(0, len(perm), 512):
            bi = perm[b:b + 512]
            loss = F.mse_loss(net(x[bi]), y[bi])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            hist.append(float(F.mse_loss(net(x[val_idx]), y[val_idx])))
    net.eval()
    if out_path:
        torch.save(net.state_dict(), out_path)
    return net, {"val_mse": hist, "persist_val_mse": persist, "n_windows": int(len(x)),
                 "n_params": int(sum(p.numel() for p in net.parameters())), "epochs": epochs}


class Predictor:
    """Stage 1. mode: 'lstm' (EMA fallback above the latency budget), 'persist' (ablation)."""

    def __init__(self, n: int, mode: str, net: Optional[LSTMNet], budget_us: float = 2000.0):
        self.n, self.mode, self.net, self.budget = n, mode, net, budget_us
        self.ema = None
        self.lstm_cost_us = 0.0
        self.calls = 0
        self.fallbacks = 0

    def predict(self, hist: np.ndarray) -> np.ndarray:
        """hist: [H, n, 3] latest telemetry window (oldest first). Returns mean demand next T_s."""
        cur = hist[-1, :, 0]
        self.ema = cur.copy() if self.ema is None else 0.4 * cur + 0.6 * self.ema
        self.calls += 1
        if self.mode == "persist" or hist.shape[0] < LSTM_H:
            return cur.copy()
        if self.lstm_cost_us > self.budget:
            self.fallbacks += 1
            # re-probe the LSTM cost occasionally
            if self.calls % 20 == 0:
                self.lstm_cost_us *= 0.5
            return self.ema.copy()
        t0 = time.perf_counter_ns()
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(np.transpose(hist[-LSTM_H:], (1, 0, 2))).astype(np.float32))
            out = self.net(x).numpy()
        el = (time.perf_counter_ns() - t0) / 1e3
        self.lstm_cost_us = el if self.lstm_cost_us == 0 else 0.7 * self.lstm_cost_us + 0.3 * el
        return out.mean(axis=1).astype(np.float64)


# ---------------------------------------------------------------------------
# Stage 2: multilevel (METIS-style) partitioning with predicted-load balance
# ---------------------------------------------------------------------------

def partition_graph(topo: Topology, node_w: np.ndarray, k_max: int = 4, eps: float = 0.25,
                    rng: Optional[np.random.Generator] = None) -> List[int]:
    """Coarsen (heavy-edge matching) -> greedy initial k-way -> boundary KL/FM refinement.

    Returns the block id of every node.  Balance (Eq. 4) is enforced on the predicted load.
    """
    n = topo.n
    k = max(1, int(math.ceil(n / k_max)))
    W = topo.affinity
    w = np.maximum(node_w, 0.02) + 0.05
    # --- coarsening
    groups = [[i] for i in range(n)]
    gw = list(w)
    A = W.copy()
    levels = []
    while len(groups) > max(2 * k, 8):
        m = len(groups)
        order = np.argsort(-A, axis=None)
        matched = np.zeros(m, dtype=bool)
        new_of = -np.ones(m, dtype=np.int64)
        nid = 0
        for flat in order:
            a, b = divmod(int(flat), m)
            if a >= b or A[a, b] <= 0:
                continue
            if not matched[a] and not matched[b] and len(groups[a]) + len(groups[b]) <= k_max:
                matched[a] = matched[b] = True
                new_of[a] = new_of[b] = nid
                nid += 1
        for a in range(m):
            if new_of[a] < 0:
                new_of[a] = nid
                nid += 1
        if nid >= m:
            break
        P = np.zeros((nid, m))
        P[new_of, np.arange(m)] = 1.0
        A2 = P @ A @ P.T
        np.fill_diagonal(A2, 0.0)
        g2 = [[] for _ in range(nid)]
        gw2 = [0.0] * nid
        for a in range(m):
            g2[new_of[a]].extend(groups[a])
            gw2[new_of[a]] += gw[a]
        levels.append(new_of)
        groups, gw, A = g2, gw2, A2
    # --- initial greedy partition on the coarsest graph (heaviest first into lightest block)
    m = len(groups)
    blk = np.zeros(m, dtype=np.int64)
    loads = np.zeros(k)
    sizes = np.zeros(k)
    for a in sorted(range(m), key=lambda x: -gw[x]):
        conn = np.array([A[a, blk == b].sum() if np.any(blk[:a] == b) else 0.0 for b in range(k)])
        ok = sizes + len(groups[a]) <= k_max + 1
        score = np.where(ok, conn - 3.0 * loads / max(1e-9, sum(gw) / k), -1e9)
        b = int(np.argmax(score))
        blk[a] = b
        loads[b] += gw[a]
        sizes[b] += len(groups[a])
    node_blk = np.zeros(n, dtype=np.int64)
    for a, g in enumerate(groups):
        node_blk[g] = blk[a]
    # --- refinement on the original graph (boundary moves, Eq. 5 gain, balance Eq. 4)
    target = w.sum() / k
    cnt = np.bincount(node_blk, minlength=k).astype(float)
    bl = np.bincount(node_blk, weights=w, minlength=k)
    for _ in range(4):
        moved = False
        for v in range(n):
            pv = node_blk[v]
            if cnt[pv] <= 1:
                continue
            conn = np.bincount(node_blk, weights=W[v], minlength=k)
            gains = conn - conn[pv]
            imb_now = max(bl[pv], 0) / target
            best, best_score = pv, 0.0
            for q in np.argsort(-gains):
                if q == pv:
                    continue
                if cnt[q] + 1 > k_max + 1:
                    continue
                new_q = (bl[q] + w[v]) / target
                if new_q > 1.0 + eps and new_q > imb_now:
                    continue
                # load-balance credit lets a hot node leave its block (dynamic coupling)
                score = gains[q] + 4.0 * (bl[pv] - bl[q] - w[v]) / target
                if score > best_score + 1e-9:
                    best, best_score = q, score
                break
            if best != pv:
                node_blk[v] = best
                cnt[pv] -= 1
                cnt[best] += 1
                bl[pv] -= w[v]
                bl[best] += w[v]
                moved = True
        if not moved:
            break
    return node_blk.tolist()


# ---------------------------------------------------------------------------
# Stages 4-5: NSGA-II and knee-point / weighted selection
# ---------------------------------------------------------------------------

def nd_sort(obj: np.ndarray) -> List[np.ndarray]:
    leq = np.all(obj[:, None, :] <= obj[None, :, :], axis=2)
    lt = np.any(obj[:, None, :] < obj[None, :, :], axis=2)
    dom = leq & lt
    cnt = dom.sum(axis=0)
    fronts = []
    remaining = np.ones(len(obj), dtype=bool)
    while remaining.any():
        f = np.where(remaining & (cnt == 0))[0]
        if len(f) == 0:
            break
        fronts.append(f)
        remaining[f] = False
        cnt = cnt - dom[f].sum(axis=0)
    return fronts


def crowding(obj: np.ndarray) -> np.ndarray:
    k = len(obj)
    if k <= 2:
        return np.full(k, np.inf)
    d = np.zeros(k)
    for m in range(obj.shape[1]):
        o = np.argsort(obj[:, m], kind="stable")
        span = obj[o[-1], m] - obj[o[0], m]
        d[o[0]] = d[o[-1]] = np.inf
        if span > 1e-12:
            d[o[1:-1]] += (obj[o[2:], m] - obj[o[:-2], m]) / span
    return d


def knee_point(front_obj: np.ndarray) -> int:
    """Eq. (9): maximum distance to the hyperplane through the extreme points (ideal side)."""
    k, q = front_obj.shape
    mn, mx = front_obj.min(axis=0), front_obj.max(axis=0)
    nf = (front_obj - mn) / np.maximum(mx - mn, 1e-12)
    if k <= 2:
        return int(np.argmin(nf.sum(axis=1)))
    ext = []
    for i in range(q):
        cand = np.where(nf[:, i] == nf[:, i].min())[0]
        ext.append(int(cand[np.argmin(nf[cand].sum(axis=1))]))
    E = nf[ext]
    normal = None
    if len(set(ext)) == q:
        try:
            nv = np.linalg.solve(E, np.ones(q))
            if np.all(np.isfinite(nv)) and np.linalg.norm(nv) > 1e-9:
                normal = nv
        except np.linalg.LinAlgError:
            normal = None
    if normal is None:
        normal = np.ones(q)
        off = float(np.mean(E @ normal))
    else:
        off = 1.0
    dist = (off - nf @ normal) / np.linalg.norm(normal)
    return int(np.argmax(dist))


@dataclass
class SubProblem:
    """One zone's placement problem: m classes onto a pool of candidate nodes."""
    pool: np.ndarray            # node ids
    feas: List[np.ndarray]      # per class, indices into pool
    lat: np.ndarray             # [m, |pool|] latency estimate at predicted demand (no co-placement)
    lat_slope: np.ndarray       # [m, |pool|] d L_hat / d demand (linearised co-placement effect)
    ddl: np.ndarray             # [m]
    energy: np.ndarray          # [m, |pool|] J per T_s
    add_dem: np.ndarray         # [m, |pool|] demand added by the class
    base_dem: np.ndarray        # [|pool|]
    prev: np.ndarray            # [m] index into pool or -1


def evaluate(sp: SubProblem, X: np.ndarray) -> np.ndarray:
    """Eq. (8) objectives for a population X [P, m] of pool indices."""
    P, m = X.shape
    rows = np.arange(m)[None, :]
    dem = np.repeat(sp.base_dem[None, :], P, axis=0)
    for c in range(m):
        np.add.at(dem, (np.arange(P), X[:, c]), sp.add_dem[c, X[:, c]])
    extra = dem[np.arange(P)[:, None], X] - sp.base_dem[X]
    lat = sp.lat[rows, X] + sp.lat_slope[rows, X] * extra
    f1 = np.max(lat / sp.ddl[None, :], axis=1)
    f2 = np.sum(sp.energy[rows, X], axis=1)
    f3 = np.std(dem, axis=1) / np.maximum(np.mean(dem, axis=1), 1e-6)
    valid = sp.prev >= 0
    f4 = np.sum((X != sp.prev[None, :]) & valid[None, :], axis=1).astype(np.float64)
    return np.stack([f1, f2, f3, f4], axis=1)


def nsga2(sp: SubProblem, pop: int, gens: int, rng: np.random.Generator,
          track: bool = False) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    m = len(sp.feas)
    X = np.zeros((pop, m), dtype=np.int64)
    for c, fl in enumerate(sp.feas):
        X[:, c] = rng.choice(fl, size=pop)
        X[0, c] = fl[int(np.argmin(sp.lat[c, fl] / sp.ddl[c]))]
        X[1, c] = fl[int(np.argmin(sp.energy[c, fl]))]
        if sp.prev[c] >= 0 and sp.prev[c] in fl:
            X[2, c] = sp.prev[c]
    obj = evaluate(sp, X)
    hist = []
    pm = 1.0 / max(1, m)
    for _ in range(gens):
        fronts = nd_sort(obj)
        rank = np.zeros(pop, dtype=np.int64)
        cd = np.zeros(pop)
        for r, f in enumerate(fronts):
            rank[f] = r
            cd[f] = crowding(obj[f])
        a, b = rng.integers(0, pop, pop), rng.integers(0, pop, pop)
        win = np.where((rank[a] < rank[b]) | ((rank[a] == rank[b]) & (cd[a] >= cd[b])), a, b)
        par = X[win]
        off = par.copy()
        for i in range(0, pop - 1, 2):
            if rng.random() < 0.9:
                mask = rng.random(m) < 0.5
                off[i, mask], off[i + 1, mask] = par[i + 1, mask], par[i, mask]
        mut = rng.random((pop, m)) < pm
        for c, fl in enumerate(sp.feas):
            r = np.where(mut[:, c])[0]
            if len(r):
                off[r, c] = rng.choice(fl, size=len(r))
        allX = np.vstack([X, off])
        allO = np.vstack([obj, evaluate(sp, off)])
        # remove duplicates to keep diversity
        _, uidx = np.unique(allX, axis=0, return_index=True)
        uidx = np.sort(uidx)
        allX, allO = allX[uidx], allO[uidx]
        keep: List[int] = []
        for f in nd_sort(allO):
            if len(keep) + len(f) <= pop:
                keep.extend(f.tolist())
            else:
                c2 = crowding(allO[f])
                keep.extend(f[np.argsort(-c2)[: pop - len(keep)]].tolist())
                break
        if len(keep) < pop:  # refill with random feasible individuals
            extra = np.zeros((pop - len(keep), m), dtype=np.int64)
            for c, fl in enumerate(sp.feas):
                extra[:, c] = rng.choice(fl, size=len(extra))
            X = np.vstack([allX[keep], extra])
            obj = np.vstack([allO[keep], evaluate(sp, extra)])
        else:
            X, obj = allX[keep], allO[keep]
        if track:
            hist.append(obj[nd_sort(obj)[0]].copy())
    f0 = nd_sort(obj)[0]
    return X[f0], obj[f0], {"history": hist}


def select(front_X: np.ndarray, front_obj: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    if weights is None:
        return front_X[knee_point(front_obj)]
    mn, mx = front_obj.min(axis=0), front_obj.max(axis=0)
    nf = (front_obj - mn) / np.maximum(mx - mn, 1e-12)
    return front_X[int(np.argmin(nf @ weights))]


def hypervolume_mc(front: np.ndarray, ref: np.ndarray, rng: np.random.Generator, ideal: np.ndarray,
                   n_samples: int = 20000) -> float:
    pts = front[np.all(front <= ref, axis=1)]
    if len(pts) == 0:
        return 0.0
    s = rng.uniform(ideal, ref, size=(n_samples, len(ref)))
    dom = np.zeros(n_samples, dtype=bool)
    for p in pts:
        dom |= np.all(p <= s, axis=1)
    return float(dom.mean() * np.prod(ref - ideal))


# ---------------------------------------------------------------------------
# PPO weight agent (DWDA-RL) and DQN baseline networks
# ---------------------------------------------------------------------------

PPO_STATE_DIM = 9


class PPOPolicy(nn.Module):
    def __init__(self, s: int = PPO_STATE_DIM, h: int = 64, a: int = 4):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(s, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh())
        self.mu = nn.Linear(h, a)
        self.log_std = nn.Parameter(torch.full((a,), -0.5))
        self.v = nn.Linear(h, 1)

    def forward(self, s):
        z = self.body(s)
        return self.mu(z), self.log_std.expand(self.mu.out_features), self.v(z)


DQN_FEAT = 10


class QNet(nn.Module):
    def __init__(self, d: int = DQN_FEAT, h: int = 64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

@dataclass
class RunConfig:
    algorithm: str
    seed: int
    n_nodes: int = 16
    scenario: str = "Mixed CPS"
    load: float = 1.0
    duration_s: float = 70.0
    warmup_s: float = 10.0
    ts_s: float = 0.5                       # DWDA slow-loop period T_s
    ablation: Dict[str, bool] = field(default_factory=dict)
    stateful: bool = True                   # state locality of control loops
    nsga_pop: int = 40
    nsga_gen: int = 30
    pid_variant: str = "pid"                # pid | pid_noaw | pi | p | none
    pid_gains: Tuple[float, float, float] = (0.5, 0.1, 0.05)
    load_profile: Optional[List[Tuple[float, float]]] = None
    dwell_s: float = 4.0                    # hotspot dwell time of the background load
    keep_tel: bool = False
    collect: bool = False
    capture_subproblems: bool = False
    rl_train: bool = False                  # PPO sampling mode
    dqn_train: bool = False
    dqn_eps: float = 0.05


class Sim:
    """One discrete-event run."""

    def __init__(self, cfg: RunConfig, lstm: Optional[LSTMNet] = None, ppo: Optional[PPOPolicy] = None,
                 qnet: Optional[QNet] = None, workload: Optional[Workload] = None):
        self.cfg = cfg
        self.topo = build_topology(cfg.n_nodes)
        self.wl = workload or make_workload(self.topo, cfg.seed, cfg.scenario, cfg.load, cfg.duration_s,
                                            cfg.load_profile, cfg.dwell_s)
        self.tel_all: List[np.ndarray] = []
        self.pred_log: List[Tuple[int, np.ndarray]] = []
        self.scen = SCENARIOS[cfg.scenario]
        self.lstm, self.ppo, self.qnet = lstm, ppo, qnet
        self.rng = np.random.default_rng([cfg.seed, 99])            # decision randomness
        self.nsga_rng = np.random.default_rng([cfg.seed, 7])
        n = self.topo.n
        self.level = np.full(n, DEFAULT_LEVEL, dtype=np.int64)
        self.tel_util = np.zeros(n)        # raw utilization at current f (last report)
        self.tel_dem = np.zeros(n)         # demand at f_max (last report)
        self.tel_q = np.zeros(n)
        self.tel_hist: List[np.ndarray] = []
        self.busy_acc = np.zeros(n)        # busy core-us in current telemetry interval
        self.state_home: Dict[Tuple[int, int], int] = {}
        self.algo = cfg.algorithm
        # metrics
        self.warm_us = cfg.warmup_s * 1e6
        self.lat: List[float] = []
        self.lat_type: List[int] = []
        self.comp = {"sense_act": [], "network": [], "state": [], "queue": [], "exec": []}
        self.arrived = self.completed = self.missed = 0
        self.crit_arrived = self.crit_missed = 0
        self.type_arrived = np.zeros(N_TYPES)
        self.type_missed = np.zeros(N_TYPES)
        self.energy_j = 0.0
        self.dyn_energy_j = 0.0
        self.power_trace: List[float] = []
        self.util_trace: List[np.ndarray] = []
        self.track_err: List[float] = []
        self.level_trace: List[np.ndarray] = []
        self.jain: List[float] = []
        self.dispatch_ns: List[int] = []
        self.pipe_us: List[float] = []
        self.stage_us: List[np.ndarray] = []
        self.migrations = 0
        self.spills = 0
        self.safety_viol = 0
        self.pred_err: List[Tuple[np.ndarray, np.ndarray]] = []
        self.period_lat: List[float] = []
        self.period_miss = 0
        self.period_n = 0
        self.period_energy = 0.0
        self.rl_traj: List[Dict[str, Any]] = []
        self.subproblems: List[SubProblem] = []
        self.task_log: List[Tuple[float, int, int]] = []    # (arrival s, miss, sil) for step tests
        self.dqn_buffer: List[Tuple[np.ndarray, float]] = []
        self.non_cloud = np.array([t != "cloud" for t in self.topo.tier])
        self.rt_pool = np.where(self.non_cloud)[0]     # every scheduler places on edge + fog nodes
        self._init_algorithm()

    # ------------------------------------------------------------------ setup
    def _init_algorithm(self):
        topo, a = self.topo, self.algo
        n, Z = topo.n, topo.n_zones
        self.rr = 0
        if a in ("DWDA", "DWDA-RL"):
            ab = self.cfg.ablation
            self.use_pred = ab.get("pred", True)
            self.use_dynpart = ab.get("dynpart", True)
            self.use_filter = ab.get("filter", True)
            self.use_nsga = ab.get("nsga", True)
            self.use_hyst = ab.get("hyst", True)
            self.use_pid = ab.get("pid", True) and self.cfg.pid_variant != "none"
            self.predictor = Predictor(n, "lstm" if (self.use_pred and self.lstm is not None) else "persist", self.lstm)
            self.blocks = partition_graph(topo, np.full(n, 0.35))
            self.primary = -np.ones((Z, N_TYPES), dtype=np.int64)
            self.backups = [[[] for _ in range(N_TYPES)] for _ in range(Z)]
            self.last_mig = np.full((Z, N_TYPES), -100, dtype=np.int64)
            self.frozen = np.zeros((Z, N_TYPES))
            self.cls_count = np.zeros((Z, N_TYPES))
            self.cls_rate = np.full((Z, N_TYPES), 0.0)
            self.cycle = 0
            self.pid_int = np.zeros(n)
            self.pid_prev = np.zeros(n)
            self.guard = np.zeros(n, dtype=np.int64)
            self.rl_weights = None
            # initial placement: latency-greedy on uniform demand (same start for every variant)
            dem0 = np.full(n, 0.35)
            for z in range(Z):
                src = topo.zone_edges[z][0]
                pool = np.array(sorted(set(topo.zone_edges[z] + [topo.zone_fog[z]])))
                for k in range(N_TYPES):
                    L = estimate_zone(topo, k, z, pool, dem0[pool], self.level[pool],
                                      exec_scale=self.scen["exec_scale"])
                    o = np.argsort(L)
                    self.primary[z, k] = pool[o[0]]
                    self.backups[z][k] = [int(pool[j]) for j in o[1:3]]
        elif a == "K8s HPA":
            # replicas spread over zones (topology spread constraint), 50 % of nodes initially
            order = []
            for r in range(max(len(e) for e in topo.zone_edges)):
                for z in range(Z):
                    if r < len(topo.zone_edges[z]):
                        order.append(topo.zone_edges[z][r])
            order += topo.fog_idx
            self.hpa_order = order
            self.hpa_active = max(2, int(math.ceil(0.5 * len(order))))
        elif a == "Static Partition":
            self.blocks = partition_graph(topo, np.full(n, 0.35))
            self.zone_block_nodes = []
            for z in range(Z):
                bset = {self.blocks[e] for e in topo.zone_edges[z]}
                self.zone_block_nodes.append([i for i in range(n) if self.blocks[i] in bset and topo.tier[i] != "cloud"])
            self.sp_rr = np.zeros(Z, dtype=np.int64)

    # ------------------------------------------------------------------ dispatch
    def _features_dqn(self, k: int, src: int, cands: np.ndarray) -> np.ndarray:
        t = self.topo
        sil = SPEC_ARR["sil"][k]
        return np.stack([
            t.delay[src, cands] / 600.0,
            self.tel_util[cands],
            np.minimum(self.tel_q[cands] / 4.0, 2.0),
            t.speed[cands] * DVFS[self.level[cands]] / 1.6,
            (t.zone[cands] == t.zone[src]).astype(float),
            t.gpu[cands].astype(float),
            np.full(len(cands), sil / 4.0),
            np.full(len(cands), SPEC_ARR["work_us"][k] / 500.0),
            np.full(len(cands), SPEC_ARR["deadline_us"][k] / 1200.0),
            np.full(len(cands), SPEC_ARR["state_kb"][k] / 32.0),
        ], axis=1).astype(np.float32)

    def dispatch(self, i: int) -> int:
        wl, topo, a = self.wl, self.topo, self.algo
        k = int(wl.ttype[i])
        z = int(wl.zone[i])
        src = int(topo.device_edge[wl.device[i]])
        n = topo.n
        if a in ("DWDA", "DWDA-RL"):
            self.cls_count[z, k] += 1
            p = int(self.primary[z, k])
            if self.use_pid and self.tel_util[p] > RHO_HI and self.backups[z][k]:
                b = np.array(self.backups[z][k])
                L = estimate_latency(topo, k, src, b, self.tel_dem[b], self.level[b], self.tel_q[b] / topo.cores[b],
                                     self.scen["exec_scale"])
                Lp = estimate_latency(topo, k, src, p, self.tel_dem[p], self.level[p], self.tel_q[p] / topo.cores[p],
                                      self.scen["exec_scale"])
                j = int(np.argmin(L))
                if L[j] < Lp:
                    self.spills += 1
                    return int(b[j])
            return p
        pool = self.rt_pool
        if a == "Round Robin":
            self.rr += 1
            return int(pool[self.rr % len(pool)])
        if a == "Least Loaded":
            u = self.tel_util[pool]
            return int(pool[np.flatnonzero(u == u.min())[0]])
        if a == "EDF Global":
            cands = pool
            L = estimate_latency(topo, k, src, cands, self.tel_dem[cands], self.level[cands],
                                 self.tel_q[cands] / topo.cores[cands], self.scen["exec_scale"])
            return int(np.argmin(L))
        if a == "K8s HPA":
            act = self.hpa_order[: self.hpa_active]
            return int(act[int(self.rng.integers(0, len(act)))])
        if a == "DQN Scheduler":
            cands = pool if len(pool) <= 64 else self.rng.choice(pool, size=32, replace=False)
            x = self._features_dqn(k, src, cands)
            if self.cfg.dqn_train and self.rng.random() < self.cfg.dqn_eps:
                j = int(self.rng.integers(0, len(cands)))
            else:
                with torch.no_grad():
                    j = int(torch.argmax(self.qnet(torch.from_numpy(x))))
            self._dqn_last = x[j]
            return int(cands[j])
        if a == "Static Partition":
            nodes = self.zone_block_nodes[z]
            self.sp_rr[z] += 1
            return nodes[self.sp_rr[z] % len(nodes)]
        if a == "Traditional SCADA":
            # fixed master/RTU assignment: local loops on the zone's RTU host, supervisory on the zone's FEP
            if TASK_TYPES[k] in ("Process", "Monitor"):
                return topo.zone_fog[z]
            return topo.zone_edges[z][0]
        raise ValueError(a)

    # ------------------------------------------------------------------ task process
    def task(self, env, i: int, res: List[simpy.PriorityResource]):
        wl, topo, cfg = self.wl, self.topo, self.cfg
        k = int(wl.ttype[i])
        z = int(wl.zone[i])
        dev = int(wl.device[i])
        src = int(topo.device_edge[dev])
        sil = int(SPEC_ARR["sil"][k])
        ddl = float(wl.deadline_us[i])
        arr = env.now
        post = arr >= self.warm_us
        if post:
            self.arrived += 1
            self.type_arrived[k] += 1
            if sil >= 3:
                self.crit_arrived += 1
        t0 = time.perf_counter_ns()
        node = self.dispatch(i)
        self.dispatch_ns.append(time.perf_counter_ns() - t0)
        dqn_x = getattr(self, "_dqn_last", None) if self.algo == "DQN Scheduler" else None
        if self.algo in ("DWDA", "DWDA-RL") and self.frozen[z, k] > env.now:
            yield env.timeout(self.frozen[z, k] - env.now)
        if sil >= 3 and self.algo in ("DWDA", "DWDA-RL") and topo.zone[node] != z and topo.tier[node] != "fog":
            if post:
                self.safety_viol += 1
        # state locality (stateful control loops)
        st_us = 0.0
        if cfg.stateful and SPEC_ARR["state_kb"][k] > 0:
            key = (dev, k)
            home = self.state_home.get(key, node)
            if home != node:
                st_us = 25.0 + SPEC_ARR["state_kb"][k] * 8192.0 / topo.bw[home, node] + topo.delay[home, node]
            self.state_home[key] = node
        h = topo.hops[src, node]
        d = topo.delay[src, node]
        b = topo.bw[src, node]
        tx_up = SPEC_ARR["data_kb"][k] * 8192.0 / b
        tx_dn = max(1.0, 0.25 * SPEC_ARR["data_kb"][k]) * 8192.0 / b
        up = wl.sense_us[i] + d + tx_up + float(tas_wait(h, sil, wl.u_tas[i])) + 2.0 * max(1, h) * wl.jit_up[i]
        yield env.timeout(up + st_us)
        q0 = env.now
        prio = ddl + arr if self.algo == "EDF Global" else 5 - sil
        req = res[node].request(priority=prio)
        yield req
        qwait = env.now - q0
        f = DVFS[self.level[node]]
        s_idx = min(len(wl.bg) - 1, int(env.now / 1e6 / TEL_DT_S))
        rho = min(0.95, wl.bg[s_idx, node] / f)
        s_bg = BG_SERVICE_US / (topo.speed[node] * f)
        if wl.u_bg[i] < rho:
            bgw = wl.e_bg[i] * s_bg / (1.0 if sil >= 3 else (1.0 - rho))
        else:
            bgw = 0.0
        gpu = SPEC_ARR["gpu"][k] if topo.gpu[node] else 1.0
        ex = wl.work_us[i] / (topo.speed[node] * gpu * f)
        yield env.timeout(bgw + ex)
        self.busy_acc[node] += ex
        if post:
            self.dyn_energy_j += (topo.peak_w[node] - topo.idle_w[node]) / topo.cores[node] * f ** 3 * ex * 1e-6
        res[node].release(req)
        dn = 0.55 * d + tx_dn + 1.5 * max(1, h) * wl.jit_dn[i] + wl.act_us[i]
        yield env.timeout(dn)
        e2e = env.now - arr
        miss = e2e > ddl
        self.period_lat.append(e2e)
        self.period_n += 1
        self.period_miss += int(miss)
        if dqn_x is not None and self.cfg.dqn_train:
            self.dqn_buffer.append((dqn_x, -min(3.0, e2e / ddl) - (1.0 if miss else 0.0)))
        if cfg.load_profile:
            self.task_log.append((arr / 1e6, int(miss), sil))
        if post:
            self.completed += 1
            self.lat.append(e2e)
            self.lat_type.append(k)
            if miss:
                self.missed += 1
                self.type_missed[k] += 1
                if sil >= 3:
                    self.crit_missed += 1
            if cfg.collect:
                self.comp["sense_act"].append(wl.sense_us[i] + wl.act_us[i])
                self.comp["network"].append(up + dn - wl.sense_us[i] - wl.act_us[i])
                self.comp["state"].append(st_us)
                self.comp["queue"].append(qwait + bgw)
                self.comp["exec"].append(ex)

    def arrivals(self, env, res):
        for i, t in enumerate(self.wl.t_us):
            if t > env.now:
                yield env.timeout(t - env.now)
            env.process(self.task(env, i, res))

    # ------------------------------------------------------------------ telemetry + governors
    def telemetry(self, env, res):
        topo = self.topo
        n = topo.n
        dt_us = TEL_DT_S * 1e6
        while True:
            yield env.timeout(dt_us)
            s_idx = min(len(self.wl.bg) - 1, int(env.now / 1e6 / TEL_DT_S))
            f = DVFS[self.level]
            fg = self.busy_acc / (topo.cores * dt_us)
            self.busy_acc[:] = 0.0
            raw = np.minimum(1.0, self.wl.bg[s_idx] / f + fg)
            self.tel_util = raw
            self.tel_dem = np.minimum(1.0, self.wl.bg[s_idx] + fg * f)
            self.tel_q = np.array([len(r.queue) for r in res], dtype=np.float64)
            prev_dem = self.tel_hist[-1][:, 0] if self.tel_hist else self.tel_dem
            frame = np.stack([self.tel_dem, self.tel_dem - prev_dem, np.minimum(self.tel_q / 4.0, 1.0)], axis=1)
            self.tel_hist.append(frame)
            if self.cfg.keep_tel or self.algo in ("DWDA", "DWDA-RL"):
                self.tel_all.append(frame)
            if len(self.tel_hist) > 64:
                self.tel_hist.pop(0)
            p = topo.idle_w + (topo.peak_w - topo.idle_w) * raw * f ** 3
            ptot = float(p.sum())
            self.period_energy += ptot * TEL_DT_S
            if env.now > self.warm_us:
                self.energy_j += ptot * TEL_DT_S
                self.power_trace.append(ptot)
                u = raw[self.non_cloud]
                self.jain.append(float(u.sum() ** 2 / (len(u) * np.sum(u ** 2))))
            if self.cfg.collect or self.cfg.load_profile:
                self.util_trace.append(raw.copy())
                self.track_err.append(float(np.mean(np.abs(raw[self.non_cloud] - 0.70))))
                self.level_trace.append(self.level.copy())
            self._governor(raw)

    def _governor(self, raw: np.ndarray):
        """Stage 7 (DWDA) or the Linux 'ondemand'-style governor used by every baseline."""
        a = self.algo
        if a in ("DWDA", "DWDA-RL") and self.use_pid:
            kp, ki, kd = self.cfg.pid_gains
            var = self.cfg.pid_variant
            if var == "pi":
                kd = 0.0
            elif var == "p":
                ki = kd = 0.0
            e = raw - 0.70                                   # Eq. (11): e_r = rho_r - rho_target
            self.pid_int += e * TEL_DT_S
            if var != "pid_noaw":
                np.clip(self.pid_int, -0.5, 0.5, out=self.pid_int)
            der = (e - self.pid_prev) / TEL_DT_S
            self.pid_prev = e
            u = kp * e + ki * self.pid_int + kd * der
            f_new = np.clip(DVFS[self.level] * (1.0 + u), DVFS[0], DVFS[-1])   # Eq. (12)
            lvl = np.abs(f_new[:, None] - DVFS[None, :]).argmin(axis=1)
            self.level = np.maximum(lvl, self.guard)          # deadline guard (Sec. III-H)
            self.level[[i for i in range(self.topo.n) if self.topo.tier[i] == "cloud"]] = DEFAULT_LEVEL
        else:
            # ondemand: jump to f_max above 80 % utilization, otherwise lowest f keeping util <= 80 %
            f = DVFS[self.level]
            dem = raw * f
            need = dem / 0.8
            lvl = np.searchsorted(DVFS, need - 1e-9)
            lvl = np.where(raw > 0.8, len(DVFS) - 1, np.clip(lvl, 0, len(DVFS) - 1))
            self.level = lvl.astype(np.int64)

    # ------------------------------------------------------------------ DWDA slow loop
    def _rl_state(self, pred: np.ndarray) -> np.ndarray:
        nc = pred[self.non_cloud]
        lat = np.array(self.period_lat) if self.period_lat else np.array([0.0])
        return np.array([
            float(np.mean(nc)), float(np.std(nc)), float(np.max(nc)),
            float(np.mean(self.tel_q)) / 2.0, float(np.max(self.tel_q)) / 4.0,
            float(self.cls_rate.sum()) / (SCENARIOS[self.cfg.scenario]["rate_hz"] * 2.0),
            self.period_miss / max(1, self.period_n) * 10.0,
            float(np.percentile(lat, 99)) / 1000.0,
            self.period_energy / max(1e-9, self.cfg.ts_s) / 400.0,
        ], dtype=np.float32)

    def control(self, env):
        topo, cfg = self.topo, self.cfg
        n, Z = topo.n, topo.n_zones
        ts_us = cfg.ts_s * 1e6
        es = self.scen["exec_scale"]
        while True:
            yield env.timeout(ts_us)
            if len(self.tel_hist) < 2:
                continue
            self.cycle += 1
            st = np.zeros(6)
            t_all = time.perf_counter_ns()
            # class arrival rates (EMA, tasks/s)
            self.cls_rate = 0.5 * self.cls_rate + 0.5 * self.cls_count / cfg.ts_s
            self.cls_count[:] = 0
            # ---- RL bookkeeping: reward of the previous decision (Eq. 14)
            if self.algo == "DWDA-RL" and self.rl_traj and "r" not in self.rl_traj[-1]:
                lat = np.array(self.period_lat) if self.period_lat else np.array([0.0])
                p99 = float(np.percentile(lat, 99))
                dmr = self.period_miss / max(1, self.period_n)
                e_norm = self.period_energy / (cfg.ts_s * 400.0)
                self.rl_traj[-1]["r"] = -1.0 * p99 / 1000.0 - 0.5 * e_norm + 0.5 * float(dmr == 0.0) - 5.0 * dmr
            # ---- Stage 1
            t0 = time.perf_counter_ns()
            hist = np.array(self.tel_hist[-LSTM_H:])
            pred = self.predictor.predict(hist)
            st[0] = (time.perf_counter_ns() - t0) / 1e3
            if self.use_pred or True:
                self.pred_log.append((len(self.tel_all), pred.copy()))
            # ---- RL action
            if self.algo == "DWDA-RL" and self.ppo is not None:
                s = self._rl_state(pred)
                with torch.no_grad():
                    mu, ls, v = self.ppo(torch.from_numpy(s)[None])
                if cfg.rl_train:
                    dist = torch.distributions.Normal(mu[0], ls.exp())
                    act = dist.sample()
                    self.rl_traj.append({"s": s, "a": act.numpy(), "logp": float(dist.log_prob(act).sum()),
                                         "v": float(v[0, 0])})
                else:
                    act = mu[0]
                w = torch.softmax(act, dim=-1).numpy().astype(np.float64)
                self.rl_weights = w
            self.period_lat, self.period_miss, self.period_n, self.period_energy = [], 0, 0, 0.0
            # ---- Stage 2
            t0 = time.perf_counter_ns()
            if self.use_dynpart:
                self.blocks = partition_graph(topo, pred)
            st[1] = (time.perf_counter_ns() - t0) / 1e3
            blocks = np.array(self.blocks)
            new_primary = self.primary.copy()
            new_backups = [[list(b) for b in row] for row in self.backups]
            cost_old = np.zeros((Z, N_TYPES))
            cost_new = np.zeros((Z, N_TYPES))
            infeasible_cur = np.zeros((Z, N_TYPES), dtype=bool)
            for z in range(Z):
                src = topo.zone_edges[z][0]
                # ---- Stage 3: candidate pool and feasibility (Eq. 6)
                t0 = time.perf_counter_ns()
                bset = set(blocks[topo.zone_edges[z]].tolist())
                pool = sorted(set([i for i in range(n) if blocks[i] in bset and topo.tier[i] != "cloud"]
                                  + [topo.zone_fog[z]]))
                pool = np.array(pool, dtype=np.int64)
                lam = self.cls_rate[z]
                m = N_TYPES
                lat = np.zeros((m, len(pool)))
                slope = np.zeros((m, len(pool)))
                energy = np.zeros((m, len(pool)))
                add = np.zeros((m, len(pool)))
                feas = []
                lv = self.level[pool]
                for k in range(m):
                    lat[k] = estimate_zone(topo, k, z, pool, pred[pool], lv, exec_scale=es)
                    slope[k] = (estimate_zone(topo, k, z, pool, pred[pool] + 0.05, lv, exec_scale=es) - lat[k]) / 0.05
                    gpu = np.where(topo.gpu[pool], SPEC_ARR["gpu"][k], 1.0)
                    ex = SPEC_ARR["work_us"][k] * es / (topo.speed[pool] * gpu)
                    add[k] = lam[k] * ex * 1e-6 / topo.cores[pool]
                    f = DVFS[lv]
                    energy[k] = lam[k] * cfg.ts_s * (topo.peak_w[pool] - topo.idle_w[pool]) / topo.cores[pool] \
                        * f ** 2 * ex * 1e-6
                    sil = SPEC_ARR["sil"][k]
                    ok = np.ones(len(pool), dtype=bool)
                    if self.use_filter:
                        ok &= lat[k] <= SPEC_ARR["deadline_us"][k] * self.scen["deadline_scale"]
                        ok &= pred[pool] + add[k] <= 0.9
                        if sil >= 3:
                            ok &= (topo.zone[pool] == z) | np.array([topo.tier[j] == "fog" and topo.zone_fog[z] == j
                                                                     for j in pool])
                        ok &= np.array([topo.tier[j] != "cloud" or sil <= 1 for j in pool])
                    fl = np.where(ok)[0]
                    if len(fl) == 0:
                        fl = np.argsort(lat[k])[: min(2, len(pool))]
                    feas.append(fl)
                ddl = SPEC_ARR["deadline_us"] * self.scen["deadline_scale"]
                prev = np.array([int(np.where(pool == self.primary[z, k])[0][0]) if self.primary[z, k] in pool else -1
                                 for k in range(m)])
                for k in range(m):
                    infeasible_cur[z, k] = prev[k] < 0 or prev[k] not in feas[k]
                sp = SubProblem(pool, feas, lat, slope, ddl, energy, add, pred[pool].copy(), prev)
                if cfg.capture_subproblems and env.now >= self.warm_us:
                    self.subproblems.append(sp)
                st[2] += (time.perf_counter_ns() - t0) / 1e3
                # ---- Stages 4-5
                t0 = time.perf_counter_ns()
                if self.use_nsga:
                    FX, FO = nsga2(sp, cfg.nsga_pop, cfg.nsga_gen, self.nsga_rng)[:2]
                    st[3] += (time.perf_counter_ns() - t0) / 1e3
                    t0 = time.perf_counter_ns()
                    x = select(FX, FO, self.rl_weights if self.algo == "DWDA-RL" else None)
                    st[4] += (time.perf_counter_ns() - t0) / 1e3
                else:
                    # ablation: sequential latency-greedy in SIL order with co-placement load
                    dem = sp.base_dem.copy()
                    x = np.zeros(m, dtype=np.int64)
                    for k in np.argsort(-SPEC_ARR["sil"], kind="stable"):
                        fl = feas[k]
                        Lk = lat[k, fl] + slope[k, fl] * (dem[fl] - sp.base_dem[fl])
                        j = fl[int(np.argmin(Lk / ddl[k]))]
                        x[k] = j
                        dem[j] += add[k, j]
                    st[3] += (time.perf_counter_ns() - t0) / 1e3
                emax = np.maximum(energy.max(axis=1), 1e-12)
                for k in range(m):
                    j = int(x[k])
                    new_primary[z, k] = pool[j]
                    alt = [int(pool[q]) for q in feas[k][np.argsort(lat[k, feas[k]])] if q != j][:2]
                    new_backups[z][k] = alt
                    cn = lat[k, j] / ddl[k] + 0.25 * energy[k, j] / emax[k]
                    if prev[k] >= 0:
                        co = lat[k, prev[k]] / ddl[k] + 0.25 * energy[k, prev[k]] / emax[k]
                    else:
                        co = np.inf
                    cost_old[z, k], cost_new[z, k] = co, cn
            # ---- Stage 6: hysteresis (Eqs. 10-11, Algorithm 1 lines 13-22)
            t0 = time.perf_counter_ns()
            ddl_all = SPEC_ARR["deadline_us"] * self.scen["deadline_scale"]
            cands = []
            for z in range(Z):
                for k in range(N_TYPES):
                    a_old, a_new = int(self.primary[z, k]), int(new_primary[z, k])
                    if a_old == a_new:
                        continue
                    xfer = 25.0 + SPEC_ARR["state_kb"][k] * 8192.0 / topo.bw[a_old, a_new] + topo.delay[a_old, a_new]
                    c_mig = xfer / ddl_all[k]                                    # Eq. (11)
                    if not np.isfinite(cost_old[z, k]):
                        imp = 1.0
                    else:
                        imp = (cost_old[z, k] - cost_new[z, k]) / max(1e-9, cost_old[z, k])
                    forced = infeasible_cur[z, k] and not self.use_hyst is False
                    if self.use_hyst:
                        if self.cycle - self.last_mig[z, k] < 3 and not infeasible_cur[z, k]:
                            continue
                        if not (imp > 0.15 or infeasible_cur[z, k]):                 # Eq. (10)
                            continue
                    cands.append((imp - c_mig + (10.0 if forced else 0.0), z, k, c_mig, xfer))
            cands.sort(key=lambda c: -c[0])
            budget, approved = 0.0, 0
            for score, z, k, c_mig, xfer in cands:
                if self.use_hyst:
                    if approved >= 5 or budget + c_mig > 1.0:                       # M_max, theta_mig
                        continue
                old = int(self.primary[z, k])
                self.primary[z, k] = new_primary[z, k]
                self.last_mig[z, k] = self.cycle
                self.frozen[z, k] = env.now + xfer
                if SPEC_ARR["state_kb"][k] > 0:
                    for dv in topo.zone_devices[z]:
                        if self.state_home.get((int(dv), k), old) == old:
                            self.state_home[(int(dv), k)] = int(new_primary[z, k])
                budget += c_mig
                approved += 1
                if env.now >= self.warm_us:
                    self.migrations += 1
            for z in range(Z):
                for k in range(N_TYPES):
                    self.backups[z][k] = [b for b in new_backups[z][k] if b != self.primary[z, k]]
            st[5] = (time.perf_counter_ns() - t0) / 1e3
            # deadline guard for Stage 7: lowest level meeting every hosted class's deadline estimate
            if self.use_pid:
                guard = np.zeros(n, dtype=np.int64)
                for z in range(Z):
                    src = topo.zone_edges[z][0]
                    for k in range(N_TYPES):
                        p = int(self.primary[z, k])
                        if topo.tier[p] == "cloud":
                            continue
                        for lvl in range(len(DVFS)):
                            if estimate_zone(topo, k, z, p, pred[p], lvl, exec_scale=es)[0] <= 0.85 * ddl_all[k]:
                                break
                        guard[p] = max(guard[p], lvl)
                self.guard = guard
            total = (time.perf_counter_ns() - t_all) / 1e3
            if env.now >= self.warm_us:
                self.pipe_us.append(total)
                self.stage_us.append(st)

    def hpa(self, env):
        topo = self.topo
        while True:
            yield env.timeout(15e6)                         # HPA sync period 15 s
            act = self.hpa_order[: self.hpa_active]
            u = float(np.mean(self.tel_util[act]))
            if abs(u / 0.7 - 1.0) > 0.1:                    # 10 % tolerance
                desired = int(math.ceil(self.hpa_active * u / 0.7))
                if desired > self.hpa_active:               # scale-down stabilisation window 300 s > run
                    self.hpa_active = min(len(self.hpa_order), desired)

    # ------------------------------------------------------------------ run
    def run(self) -> Dict[str, Any]:
        cfg = self.cfg
        env = simpy.Environment()
        res = [simpy.PriorityResource(env, capacity=int(c)) for c in self.topo.cores]
        env.process(self.arrivals(env, res))
        env.process(self.telemetry(env, res))
        if self.algo in ("DWDA", "DWDA-RL"):
            env.process(self.control(env))
        if self.algo == "K8s HPA":
            env.process(self.hpa(env))
        env.run(until=cfg.duration_s * 1e6 + 5e3)
        return self.summary()

    def summary(self) -> Dict[str, Any]:
        cfg = self.cfg
        lat = np.array(self.lat) if self.lat else np.array([np.nan])
        ev = cfg.duration_s - cfg.warmup_s
        out = dict(
            algorithm=self.algo, seed=cfg.seed, n_nodes=self.topo.n, n_switches=self.topo.n_switches,
            n_devices=self.topo.n_devices, n_zones=self.topo.n_zones, scenario=cfg.scenario, load=cfg.load,
            eval_s=ev, arrived=self.arrived, completed=self.completed,
            offered_tps=self.arrived / ev, throughput_tps=self.completed / ev,
            lat_mean_us=float(np.mean(lat)), lat_p50_us=float(np.percentile(lat, 50)),
            lat_p95_us=float(np.percentile(lat, 95)), lat_p99_us=float(np.percentile(lat, 99)),
            lat_p999_us=float(np.percentile(lat, 99.9)), lat_max_us=float(np.max(lat)),
            dmr_pct=100.0 * self.missed / max(1, self.arrived),
            crit_dmr_pct=100.0 * self.crit_missed / max(1, self.crit_arrived),
            type_dmr_pct=(100.0 * self.type_missed / np.maximum(1, self.type_arrived)).tolist(),
            energy_kj=self.energy_j / 1e3, avg_power_w=self.energy_j / ev,
            energy_per_task_mj=1e3 * self.energy_j / max(1, self.completed),
            dyn_energy_per_task_mj=1e3 * self.dyn_energy_j / max(1, self.completed),
            jain=float(np.mean(self.jain)) if self.jain else float("nan"),
            dispatch_us_mean=float(np.mean(self.dispatch_ns)) / 1e3 if self.dispatch_ns else 0.0,
            dispatch_us_p99=float(np.percentile(self.dispatch_ns, 99)) / 1e3 if self.dispatch_ns else 0.0,
            pipeline_us_mean=float(np.mean(self.pipe_us)) if self.pipe_us else 0.0,
            pipeline_us_p99=float(np.percentile(self.pipe_us, 99)) if self.pipe_us else 0.0,
            stage_us_mean=(np.mean(np.array(self.stage_us), axis=0).tolist() if self.stage_us else [0.0] * 6),
            migrations=self.migrations, migrations_per_min=self.migrations / (ev / 60.0),
            spills=self.spills, safety_violations=self.safety_viol,
        )
        if self.algo in ("DWDA", "DWDA-RL"):
            out["lstm_fallback_rate"] = self.predictor.fallbacks / max(1, self.predictor.calls)
            out["lstm_cost_us"] = self.predictor.lstm_cost_us
            tel = np.array(self.tel_all)
            steps = int(round(cfg.ts_s / TEL_DT_S))
            warm_tick = int(cfg.warmup_s / TEL_DT_S)
            pe, pp, pm = [], [], []
            for tick, pred in self.pred_log:
                if tick < warm_tick or tick + steps > len(tel):
                    continue
                real = tel[tick:tick + steps, :, 0].mean(axis=0)
                pe.append(pred - real)
                pp.append(tel[tick - 1, :, 0] - real)
            if pe:
                pe, pp = np.concatenate(pe), np.concatenate(pp)
                out["pred_rmse"] = float(np.sqrt(np.mean(pe ** 2)))
                out["persist_rmse"] = float(np.sqrt(np.mean(pp ** 2)))
        if cfg.collect:
            out["samples"] = dict(
                lat=lat.tolist(), lat_type=self.lat_type,
                comp={k: float(np.mean(v)) if v else 0.0 for k, v in self.comp.items()},
                power_trace=self.power_trace,
            )
        if cfg.load_profile:
            ut = np.array(self.util_trace)
            lv = np.array(self.level_trace)
            out["trace"] = dict(track_err=self.track_err, task_log=self.task_log,
                                util_mean=ut[:, self.non_cloud].mean(axis=1).tolist(),
                                util_max=ut[:, self.non_cloud].max(axis=1).tolist(),
                                freq_mean=DVFS[lv[:, self.non_cloud]].mean(axis=1).tolist(),
                                power=self.power_trace)
        return out


def run_trial(cfg: RunConfig, lstm=None, ppo=None, qnet=None) -> Dict[str, Any]:
    return Sim(cfg, lstm=lstm, ppo=ppo, qnet=qnet).run()


# ---------------------------------------------------------------------------
# Training of the learned components (disjoint seeds)
# ---------------------------------------------------------------------------

def train_dqn(seeds: List[int], episodes: int = 40, duration_s: float = 20.0) -> Tuple[QNet, Dict[str, Any]]:
    """Value-based dispatcher: Q(s,a) regressed on the immediate reward (gamma = 0, contextual bandit),
    experience replay, epsilon-greedy exploration decaying 1.0 -> 0.05."""
    torch.manual_seed(1)
    q = QNet()
    opt = torch.optim.Adam(q.parameters(), lr=1e-3)
    buf_x, buf_r = [], []
    curve = []
    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / (0.6 * episodes))
        sd = seeds[ep % len(seeds)]
        load = float(np.random.default_rng(sd + ep).uniform(0.7, 1.6))
        cfg = RunConfig("DQN Scheduler", sd, duration_s=duration_s, warmup_s=2.0, load=load,
                        dqn_train=True, dqn_eps=eps)
        sim = Sim(cfg, qnet=q)
        res = sim.run()
        for x, r in sim.dqn_buffer:
            buf_x.append(x)
            buf_r.append(r)
        buf_x, buf_r = buf_x[-60000:], buf_r[-60000:]
        X = torch.from_numpy(np.array(buf_x))
        R = torch.tensor(buf_r, dtype=torch.float32)
        for _ in range(200):
            bi = torch.randint(0, len(X), (256,))
            loss = F.mse_loss(q(X[bi]), R[bi])
            opt.zero_grad()
            loss.backward()
            opt.step()
        curve.append({"episode": ep + 1, "eps": eps, "load": load, "dmr_pct": res["dmr_pct"],
                      "p99_us": res["lat_p99_us"], "loss": float(loss)})
    q.eval()
    return q, {"curve": curve}


def train_ppo(lstm: LSTMNet, seeds: List[int], episodes: int = 120, duration_s: float = 12.0,
              batch_eps: int = 4, epochs: int = 6) -> Tuple[PPOPolicy, Dict[str, Any]]:
    """PPO (clip 0.2, GAE lambda 0.95, gamma 0.9) on episodes of the simulator itself."""
    torch.manual_seed(2)
    pol = PPOPolicy()
    opt = torch.optim.Adam(pol.parameters(), lr=3e-4)
    gamma, lam, clip = 0.9, 0.95, 0.2
    curve = []
    batch: List[Dict[str, Any]] = []
    for ep in range(episodes):
        sd = seeds[ep % len(seeds)]
        load = float(np.random.default_rng(sd + 3 * ep).uniform(0.7, 1.6))
        cfg = RunConfig("DWDA-RL", sd, duration_s=duration_s, warmup_s=2.0, load=load, rl_train=True)
        sim = Sim(cfg, lstm=lstm, ppo=pol)
        res = sim.run()
        traj = [t for t in sim.rl_traj if "r" in t]
        if not traj:
            continue
        r = np.array([t["r"] for t in traj])
        v = np.array([t["v"] for t in traj])
        adv = np.zeros_like(r)
        g = 0.0
        for t in reversed(range(len(r))):
            nv = v[t + 1] if t + 1 < len(r) else 0.0
            delta = r[t] + gamma * nv - v[t]
            g = delta + gamma * lam * g
            adv[t] = g
        for t, a in zip(traj, adv):
            t["adv"], t["ret"] = a, a + t["v"]
        batch.extend(traj)
        curve.append({"episode": ep + 1, "return": float(r.sum()), "mean_reward": float(r.mean()),
                      "load": load, "p99_us": res["lat_p99_us"], "dmr_pct": res["dmr_pct"],
                      "energy_kj": res["energy_kj"], "std": float(pol.log_std.exp().mean())})
        if (ep + 1) % batch_eps == 0 and batch:
            S = torch.tensor(np.array([b["s"] for b in batch]))
            A = torch.tensor(np.array([b["a"] for b in batch]))
            LP = torch.tensor([b["logp"] for b in batch])
            ADV = torch.tensor([b["adv"] for b in batch], dtype=torch.float32)
            ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
            RET = torch.tensor([b["ret"] for b in batch], dtype=torch.float32)
            for _ in range(epochs):
                mu, ls, vv = pol(S)
                dist = torch.distributions.Normal(mu, ls.exp())
                nlp = dist.log_prob(A).sum(-1)
                ratio = torch.exp(nlp - LP)
                l1 = ratio * ADV
                l2 = torch.clamp(ratio, 1 - clip, 1 + clip) * ADV
                loss = -torch.min(l1, l2).mean() + 0.5 * F.mse_loss(vv.squeeze(-1), RET) \
                    - 0.01 * dist.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                opt.step()
            batch = []
    pol.eval()
    return pol, {"curve": curve}
