# SD-SCADA Experiment Plan

This document defines the experimental methodology for evaluating the
SD-SCADA scheduling framework. It covers research questions, the experiment
matrix, metrics, statistical methods, baselines, environment, and expected
outcomes.

---

## Research Questions

| ID   | Research Question                                                                                              |
|------|---------------------------------------------------------------------------------------------------------------|
| RQ1  | Does SD-SCADA meet real-time deadline guarantees under varying workload intensities?                           |
| RQ2  | How does SD-SCADA compare to state-of-the-art schedulers in terms of latency, energy, and load balance?       |
| RQ3  | What is the impact of the LSTM prediction stage on scheduling quality compared to reactive-only scheduling?    |
| RQ4  | How does SD-SCADA scale with increasing numbers of tasks, edge nodes, and network size?                       |
| RQ5  | How resilient is SD-SCADA to node failures, link failures, and sudden workload spikes?                        |

---

## Experiment Matrix

Each experiment is defined by a combination of scenario, workload, topology
size, and the set of schedulers evaluated.

| Exp ID | RQ   | Scenario              | Workload         | Topo Size | Schedulers                   | Trials |
|--------|------|-----------------------|------------------|-----------|------------------------------|--------|
| E1     | RQ1  | Steady-state          | Constant 70%     | Medium    | All                          | 30     |
| E2     | RQ1  | Ramp-up               | Linear 30->95%   | Medium    | All                          | 30     |
| E3     | RQ2  | Mixed criticality     | Mixed SIL 1-4    | Medium    | All                          | 30     |
| E4     | RQ2  | Diurnal pattern       | Sinusoidal 24h   | Medium    | All                          | 30     |
| E5     | RQ3  | Prediction ablation   | Bursty           | Medium    | SD-SCADA, SD-SCADA-NoPred    | 30     |
| E6     | RQ3  | Prediction horizon    | Bursty           | Medium    | SD-SCADA (H=10,30,60,120)    | 30     |
| E7     | RQ4  | Small scale           | Constant 70%     | Small     | All                          | 30     |
| E8     | RQ4  | Large scale           | Constant 70%     | Large     | All                          | 30     |
| E9     | RQ4  | Very large scale      | Constant 70%     | XLarge    | SD-SCADA, EDF, Least Loaded  | 10     |
| E10    | RQ5  | Node failure          | Constant 70%     | Medium    | All                          | 30     |
| E11    | RQ5  | Link failure          | Constant 70%     | Medium    | All                          | 30     |
| E12    | RQ5  | Workload spike        | Spike to 150%    | Medium    | All                          | 30     |

### Topology Sizes

| Label   | Edge Nodes | Tasks  | SDN Switches | Field Devices |
|---------|------------|--------|--------------|---------------|
| Small   | 4          | 20     | 8            | 100           |
| Medium  | 16         | 100    | 32           | 500           |
| Large   | 64         | 500    | 128          | 2000          |
| XLarge  | 256        | 2000   | 512          | 10000         |

---

## Metrics Definitions

### Primary Metrics

| Metric                        | Symbol  | Unit     | Definition                                                        |
|-------------------------------|---------|----------|-------------------------------------------------------------------|
| Deadline Miss Ratio           | DMR     | %        | Fraction of task invocations that exceed their deadline.           |
| End-to-End Latency (P99)      | L_99    | ms       | 99th percentile task completion latency.                          |
| End-to-End Latency (Mean)     | L_mean  | ms       | Mean task completion latency across all invocations.              |
| Energy Consumption            | E_total | kWh      | Total energy consumed by all edge nodes during the experiment.    |
| Load Imbalance Index          | LII     | unitless | Standard deviation of node CPU utilizations / mean utilization.   |
| Migration Count               | M_count | count    | Total number of task migrations during the experiment.            |

### Secondary Metrics

| Metric                        | Symbol  | Unit     | Definition                                                        |
|-------------------------------|---------|----------|-------------------------------------------------------------------|
| Scheduling Overhead           | T_sched | ms       | Wall-clock time for one scheduling pipeline invocation.           |
| Throughput                    | TP      | tasks/s  | Number of task invocations completed per second.                  |
| Network Utilization           | NU      | %        | Average link utilization across all SDN links.                    |
| Recovery Time                 | T_rec   | ms       | Time from failure injection to restored deadline compliance.      |
| Prediction RMSE               | P_rmse  | %CPU     | Root mean squared error of the LSTM load forecast.                |
| Controller CPU Usage          | C_cpu   | %        | CPU utilization of the controller process.                        |

---

## Statistical Methodology

### Trial Configuration

- Each experiment is repeated for **30 independent trials** (except E9 with
  10 trials due to computational cost).
- Each trial uses a different random seed for workload generation,
  initial placement, and any stochastic algorithm components.
- Each trial runs for a **simulated duration of 3600 seconds** (1 hour) with
  a **warmup period of 300 seconds** (excluded from metric computation).

### Reporting

- Report **mean** and **95% confidence interval** for all metrics.
- Confidence intervals are computed using the Student's t-distribution:
  CI = mean +/- t_{0.025, n-1} * (std / sqrt(n)).

### Hypothesis Testing

- Use the **Wilcoxon signed-rank test** (non-parametric) to compare pairs of
  schedulers, as metric distributions may not be normal.
- Apply the **Holm-Bonferroni correction** for multiple comparisons when
  comparing SD-SCADA against all baselines simultaneously.
- Significance level: alpha = 0.05.
- Report effect sizes using **Vargha-Delaney A-hat** (A_12) statistic:
  - A_12 > 0.71 or A_12 < 0.29 indicates a large effect.
  - 0.64 < A_12 < 0.71 or 0.29 < A_12 < 0.36 indicates a medium effect.

### Ablation Studies (RQ3)

- For the prediction ablation (E5), compare SD-SCADA with and without the
  LSTM prediction stage. The no-prediction variant uses current load as the
  forecast (zero-order hold).
- For the horizon study (E6), vary the LSTM lookback window H in
  {10, 30, 60, 120} time steps and measure scheduling quality.

---

## Baseline Descriptions

| Scheduler            | Type            | Description                                                                                   |
|----------------------|-----------------|-----------------------------------------------------------------------------------------------|
| SD-SCADA (Proposed)  | Multi-objective | Full 7-stage pipeline with LSTM prediction, METIS partitioning, and NSGA-II optimization.     |
| EDF Global           | Real-time       | Global Earliest Deadline First: assigns each task to the node that can meet its deadline first.|
| Least Loaded         | Heuristic       | Assigns each task to the node with the lowest current CPU utilization.                        |
| K8s HPA              | Reactive        | Kubernetes Horizontal Pod Autoscaler emulation: scales replicas based on CPU threshold.       |
| DQN Scheduler        | RL-based        | Deep Q-Network agent trained to minimize a scalar reward combining latency and energy.        |
| Round Robin          | Static          | Cycles through nodes in fixed order, ignoring load or deadlines.                              |
| Static Partition     | Static          | Fixed assignment based on initial METIS partitioning with no runtime adaptation.              |
| Traditional SCADA    | Legacy          | Fixed assignment reflecting traditional SCADA architecture with dedicated hardware per task.   |

All baselines operate on the same topology, workload, and constraint
inputs. They differ only in the scheduling algorithm used.

---

## Hardware and Software Environment

### Hardware

| Component       | Specification                                          |
|-----------------|--------------------------------------------------------|
| Controller Host | 2x AMD EPYC 7763 (128 cores), 512 GB DDR4, Ubuntu 22.04 |
| Simulation Host | Same as controller (co-located)                        |
| GPU (training)  | 1x NVIDIA A100 80 GB (for LSTM and DQN training only)  |
| Network         | 100 Gbps InfiniBand (not a bottleneck for simulation)   |

### Software

| Component         | Version / Details                                      |
|-------------------|--------------------------------------------------------|
| Python            | 3.11                                                   |
| PyTorch           | 2.2 (LSTM training and inference)                      |
| NumPy / SciPy     | Latest stable                                          |
| pandas            | Latest stable                                          |
| NetworkX          | 3.x (topology modeling)                                |
| DEAP              | 1.4 (NSGA-II implementation)                           |
| SimPy             | 4.x (discrete-event simulation engine)                 |
| Matplotlib        | 3.x (visualization)                                    |
| OS                | Ubuntu 22.04 LTS, kernel 6.5                           |

### Simulation Parameters

| Parameter              | Value     | Notes                                   |
|------------------------|-----------|-----------------------------------------|
| Scheduling period      | 5 s       | Pipeline invoked every 5 simulated sec  |
| LSTM lookback (H)      | 60 steps  | Default; varied in E6                   |
| LSTM forecast (F)      | 10 steps  | Predict 10 future scheduling periods    |
| NSGA-II population     | 100       |                                         |
| NSGA-II generations    | 200       |                                         |
| PID K_p / K_i / K_d    | 0.5 / 0.1 / 0.05 | Tuned via Ziegler-Nichols        |
| Migration hysteresis   | 15%       | Minimum improvement to trigger move     |
| Warmup duration        | 300 s     | Excluded from metric computation        |
| Trial duration         | 3600 s    | Simulated wall-clock time               |

---

## Expected Outcomes

Based on preliminary experiments and the design of the SD-SCADA pipeline,
we expect the following outcomes:

1. **RQ1 -- Deadline Compliance**: SD-SCADA achieves a deadline miss ratio
   below 0.1% under steady-state and ramp-up workloads, outperforming all
   baselines. The LSTM prediction enables proactive resource provisioning
   before demand peaks.

2. **RQ2 -- Multi-Objective Trade-offs**: SD-SCADA achieves P99 latency
   within 80% of deadlines while consuming 15--25% less energy than EDF
   Global (which aggressively over-provisions to meet deadlines). Load
   imbalance is reduced by 30--50% compared to Least Loaded due to the
   METIS-aware placement.

3. **RQ3 -- Prediction Impact**: Removing the LSTM prediction stage
   increases the deadline miss ratio by 2--5x under bursty workloads.
   Longer lookback windows (H=60, 120) improve prediction accuracy but
   with diminishing returns beyond H=60.

4. **RQ4 -- Scalability**: SD-SCADA scheduling overhead scales
   sub-linearly with topology size due to graph partitioning reducing the
   effective problem size. At XLarge scale (256 nodes, 2000 tasks),
   scheduling completes within the 5-second period.

5. **RQ5 -- Resilience**: SD-SCADA recovers from single node failures
   within 1--2 scheduling periods (5--10 seconds) with zero deadline
   misses during recovery. Link failures are handled transparently by
   SDN fast-failover. Workload spikes to 150% are absorbed by the PID
   feedback controller within 3--5 scheduling periods.

---

## Data Collection and Reproducibility

- All experiment configurations are stored as YAML files in `configs/`.
- Raw results are written to `data/results/<experiment_id>/<scheduler>/`.
- Each trial produces a CSV with per-invocation metrics and a JSON summary.
- Random seeds are logged for full reproducibility.
- Analysis notebooks in `notebooks/` reproduce all figures and tables in the
  paper using the helper modules in `notebooks/helpers/`.
