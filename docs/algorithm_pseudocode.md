# SD-SCADA Algorithm Pseudocode

This document presents the pseudocode for each stage of the SD-SCADA
scheduling pipeline, along with auxiliary algorithms for load prediction,
graph partitioning, multi-objective optimization, migration, and feedback
control.

---

## 1. Seven-Stage Scheduling Pipeline (Overview)

```
PROCEDURE SD-SCADA-Schedule(G, T, R, C)
  INPUT:
    G = (V, E)   -- topology graph (nodes V, links E)
    T = {t_1, ..., t_m}   -- set of SCADA tasks
    R = {r_1, ..., r_n}   -- set of edge compute resources
    C             -- constraint set (deadlines, safety, energy)

  OUTPUT:
    S : T -> R    -- task-to-resource assignment

  1. forecast   <- STAGE-1-PREDICT-LOAD(T, R, history)
  2. partitions <- STAGE-2-GRAPH-PARTITION(G, forecast)
  3. candidates <- STAGE-3-CANDIDATE-FILTER(T, R, C, partitions)
  4. pareto     <- STAGE-4-MULTI-OBJECTIVE-OPTIMIZE(candidates, C)
  5. S          <- STAGE-5-SELECT-SOLUTION(pareto, C)
  6. migrations <- STAGE-6-MIGRATION-DECISION(S, S_prev)
  7. S_final    <- STAGE-7-FEEDBACK-ADJUST(S, migrations)

  RETURN S_final
END PROCEDURE
```

**Overall Time Complexity**: O(P * G_gen * m * n) where P is the NSGA-II
population size, G_gen is the number of generations, m is the number of
tasks, and n is the number of resources. Dominated by Stage 4.

---

## 2. Stage 1 -- LSTM Load Prediction

Predict future resource demand for each task over the next scheduling
horizon using a trained LSTM network.

```
PROCEDURE STAGE-1-PREDICT-LOAD(T, R, history)
  INPUT:
    T        -- set of SCADA tasks
    R        -- set of edge resources
    history  -- sliding window of past H time steps of utilization data

  OUTPUT:
    forecast -- dict mapping (task, resource_type) to predicted load vector

  // Parameters
  H      <- lookback window size (e.g., 60 time steps)
  F      <- forecast horizon (e.g., 10 time steps)
  model  <- pre-trained LSTM model

  forecast <- {}
  FOR EACH task t IN T:
    // Construct input feature matrix: [cpu, memory, network, io] x H
    X <- EXTRACT-FEATURES(history, t, H)

    // Normalize using stored min/max from training
    X_norm <- (X - X_min) / (X_max - X_min + epsilon)

    // Forward pass through LSTM
    hidden <- ZEROS(num_layers, hidden_size)
    cell   <- ZEROS(num_layers, hidden_size)
    FOR step = 1 TO H:
      hidden, cell <- LSTM-CELL(X_norm[step], hidden, cell)
    END FOR

    // Decode future F steps
    y_pred <- LINEAR-LAYER(hidden)    // shape: (F, num_resource_types)

    // De-normalize
    y_pred <- y_pred * (X_max - X_min) + X_min

    // Clamp to feasible range
    y_pred <- CLAMP(y_pred, 0, max_capacity)

    forecast[t] <- y_pred
  END FOR

  RETURN forecast
END PROCEDURE
```

**Time Complexity**: O(m * H * hidden_size^2) where m = |T|.
The LSTM forward pass per time step is O(hidden_size^2) due to
matrix-vector multiplications in the four gates.

---

## 3. Stage 2 -- METIS-Inspired Graph Partitioning

Partition the topology graph into k balanced sub-graphs to localize
communication and reduce cross-partition traffic.

```
PROCEDURE STAGE-2-GRAPH-PARTITION(G, forecast)
  INPUT:
    G = (V, E)   -- topology graph with edge weights (bandwidth, latency)
    forecast     -- predicted load per task (from Stage 1)

  OUTPUT:
    partitions   -- mapping V -> {1, ..., k}

  // Determine number of partitions
  k <- CEIL(|V| / max_partition_size)

  // Phase 1: Coarsening
  G_levels <- [G]
  WHILE |V(G_levels[-1])| > coarsen_threshold:
    G_coarse <- HEAVY-EDGE-MATCHING(G_levels[-1])
    G_levels.APPEND(G_coarse)
  END WHILE

  // Phase 2: Initial Partitioning (on coarsest graph)
  G_coarsest <- G_levels[-1]
  partitions <- GREEDY-BISECTION(G_coarsest, k)

  // Phase 3: Uncoarsening + Refinement
  FOR level = |G_levels| - 2 DOWNTO 0:
    partitions <- PROJECT-PARTITION(partitions, G_levels[level])
    partitions <- KL-REFINEMENT(G_levels[level], partitions, forecast)
  END FOR

  RETURN partitions
END PROCEDURE


PROCEDURE HEAVY-EDGE-MATCHING(G)
  // Match vertices connected by heaviest edges
  matched <- {}
  matching <- []
  FOR EACH edge (u, v) IN E(G) sorted by weight descending:
    IF u NOT IN matched AND v NOT IN matched:
      matching.APPEND((u, v))
      matched.ADD(u)
      matched.ADD(v)
    END IF
  END FOR
  // Contract matched pairs into super-vertices
  G_coarse <- CONTRACT(G, matching)
  RETURN G_coarse
END PROCEDURE


PROCEDURE KL-REFINEMENT(G, partitions, forecast)
  // Kernighan-Lin style boundary refinement
  improved <- TRUE
  WHILE improved:
    improved <- FALSE
    FOR EACH boundary vertex v:
      current_part <- partitions[v]
      best_gain <- 0
      best_part <- current_part
      FOR EACH adjacent partition p != current_part:
        gain <- COMPUTE-SWAP-GAIN(v, current_part, p, G, forecast)
        IF gain > best_gain AND BALANCE-OK(partitions, v, p):
          best_gain <- gain
          best_part <- p
        END IF
      END FOR
      IF best_part != current_part:
        partitions[v] <- best_part
        improved <- TRUE
      END IF
    END FOR
  END WHILE
  RETURN partitions
END PROCEDURE
```

**Time Complexity**: O(|E| * log|E|) for the coarsening phase (dominated by
edge sorting). KL-refinement is O(|V_boundary|^2 * k) per pass, typically
converging in a small constant number of passes.

---

## 4. Stage 3 -- Candidate Filtering

Prune the search space by removing infeasible task-resource pairings before
optimization.

```
PROCEDURE STAGE-3-CANDIDATE-FILTER(T, R, C, partitions)
  INPUT:
    T           -- set of tasks
    R           -- set of resources
    C           -- constraints (deadlines, capacity, safety)
    partitions  -- graph partition assignments

  OUTPUT:
    candidates  -- list of feasible (task, resource) pairs

  candidates <- []
  FOR EACH task t IN T:
    FOR EACH resource r IN R:
      // Check hard constraints
      IF r.available_cpu < t.cpu_demand:           CONTINUE
      IF r.available_memory < t.memory_demand:     CONTINUE
      IF LATENCY(r, t.data_source) > t.deadline:   CONTINUE
      IF t.safety_zone AND r NOT IN t.safety_zone: CONTINUE

      // Prefer same-partition placement (soft constraint)
      same_partition <- (partitions[r.node] == partitions[t.source_node])

      candidates.APPEND((t, r, same_partition))
    END FOR

    // Safety check: every task must have at least one candidate
    IF NO candidate for t:
      RAISE SchedulingError("Task {t.id} has no feasible resource")
    END IF
  END FOR

  RETURN candidates
END PROCEDURE
```

**Time Complexity**: O(m * n) where m = |T| and n = |R|. Each feasibility
check is O(1) assuming pre-computed latency tables.

---

## 5. Stage 4 -- NSGA-II Multi-Objective Optimization

Find Pareto-optimal scheduling solutions that trade off latency, energy
consumption, load balance, and migration cost.

```
PROCEDURE STAGE-4-MULTI-OBJECTIVE-OPTIMIZE(candidates, C)
  INPUT:
    candidates -- feasible (task, resource) pairs from Stage 3
    C          -- constraints and objective weights

  OUTPUT:
    pareto     -- Pareto front of scheduling solutions

  // Parameters
  POP_SIZE  <- 100
  MAX_GEN   <- 200
  P_CROSS   <- 0.9
  P_MUTATE  <- 1 / num_tasks

  // Objectives (all to MINIMIZE):
  //   f1: max task latency           (worst-case deadline proximity)
  //   f2: total energy consumption   (Watts * seconds)
  //   f3: load imbalance             (std-dev of node utilizations)
  //   f4: migration cost             (number of task moves from S_prev)

  // Initialize population
  population <- []
  FOR i = 1 TO POP_SIZE:
    individual <- RANDOM-FEASIBLE-ASSIGNMENT(candidates)
    population.APPEND(individual)
  END FOR

  // Main evolutionary loop
  FOR gen = 1 TO MAX_GEN:
    // Evaluate objectives
    FOR EACH individual IN population:
      individual.objectives <- EVALUATE(individual, C)
    END FOR

    // Non-dominated sorting
    fronts <- FAST-NON-DOMINATED-SORT(population)

    // Crowding distance
    FOR EACH front IN fronts:
      ASSIGN-CROWDING-DISTANCE(front)
    END FOR

    // Selection + Reproduction
    offspring <- []
    WHILE |offspring| < POP_SIZE:
      p1 <- TOURNAMENT-SELECT(population, fronts)
      p2 <- TOURNAMENT-SELECT(population, fronts)
      IF RANDOM() < P_CROSS:
        c1, c2 <- UNIFORM-CROSSOVER(p1, p2, candidates)
      ELSE:
        c1, c2 <- p1.copy(), p2.copy()
      END IF
      MUTATE(c1, P_MUTATE, candidates)
      MUTATE(c2, P_MUTATE, candidates)
      REPAIR-FEASIBILITY(c1, candidates)
      REPAIR-FEASIBILITY(c2, candidates)
      offspring.APPEND(c1)
      offspring.APPEND(c2)
    END WHILE

    // Elitist replacement
    combined <- population + offspring
    fronts <- FAST-NON-DOMINATED-SORT(combined)
    population <- SELECT-NEXT-GEN(fronts, POP_SIZE)
  END FOR

  // Return first Pareto front
  pareto <- fronts[0]
  RETURN pareto
END PROCEDURE


PROCEDURE EVALUATE(individual, C)
  // individual maps each task -> resource
  f1 <- MAX over all tasks t: LATENCY(individual[t], t) / t.deadline
  f2 <- SUM over all resources r: POWER-MODEL(r, load(r, individual))
  f3 <- STD-DEV over all resources r: utilization(r, individual)
  f4 <- COUNT tasks where individual[t] != S_prev[t]
  RETURN (f1, f2, f3, f4)
END PROCEDURE
```

**Time Complexity**: O(MAX_GEN * POP_SIZE^2 * num_objectives) for the
non-dominated sorting per generation. Evaluation is O(POP_SIZE * m) per
generation. Total: O(G_gen * P^2 * obj + G_gen * P * m).

---

## 6. Stage 5 -- Solution Selection

Select a single solution from the Pareto front based on operator
preferences or an automated knee-point method.

```
PROCEDURE STAGE-5-SELECT-SOLUTION(pareto, C)
  INPUT:
    pareto  -- set of Pareto-optimal solutions
    C       -- includes priority weights w_1..w_4

  OUTPUT:
    S       -- selected scheduling solution

  IF C.selection_method == "weighted":
    // Weighted compromise
    FOR EACH solution s IN pareto:
      // Normalize objectives to [0, 1]
      s.score <- SUM_i (w_i * normalize(s.objectives[i]))
    END FOR
    S <- ARGMIN(pareto, key=score)

  ELSE IF C.selection_method == "knee":
    // Knee-point detection
    // Find the solution with maximum distance to the hyperplane
    // connecting the extreme points of the Pareto front
    extremes <- GET-EXTREME-POINTS(pareto)
    hyperplane <- FIT-HYPERPLANE(extremes)
    S <- ARGMAX(pareto, key=DISTANCE-TO-HYPERPLANE(hyperplane))

  ELSE:
    // Default: minimize worst-case latency (f1)
    S <- ARGMIN(pareto, key=lambda s: s.objectives[0])
  END IF

  RETURN S
END PROCEDURE
```

**Time Complexity**: O(|pareto| * num_objectives). The Pareto front
is typically much smaller than the population, so this stage is fast.

---

## 7. Stage 6 -- Migration Decision

Determine which tasks need to be migrated from their current resource to
the newly assigned resource, applying hysteresis to avoid thrashing.

```
PROCEDURE STAGE-6-MIGRATION-DECISION(S_new, S_prev)
  INPUT:
    S_new   -- new scheduling assignment
    S_prev  -- previous (currently active) assignment

  OUTPUT:
    migrations -- list of (task, from_resource, to_resource) triples

  // Parameters
  HYSTERESIS_THRESHOLD <- 0.15   // 15% improvement required to migrate
  MAX_CONCURRENT_MIGRATIONS <- 5
  COOLDOWN_PERIOD <- 3           // scheduling periods before re-migration

  migrations <- []
  candidates <- []

  FOR EACH task t IN S_new:
    IF S_new[t] != S_prev[t]:
      // Compute benefit of migration
      old_cost <- TASK-COST(t, S_prev[t])    // latency + energy
      new_cost <- TASK-COST(t, S_new[t])
      improvement <- (old_cost - new_cost) / old_cost

      // Check cooldown
      IF t.last_migration_time + COOLDOWN_PERIOD > current_time:
        CONTINUE
      END IF

      // Apply hysteresis
      IF improvement > HYSTERESIS_THRESHOLD:
        migration_cost <- ESTIMATE-MIGRATION-COST(t, S_prev[t], S_new[t])
        net_benefit <- improvement - migration_cost
        candidates.APPEND((t, S_prev[t], S_new[t], net_benefit))
      END IF
    END IF
  END FOR

  // Sort by net benefit descending and cap concurrency
  candidates.SORT(key=net_benefit, descending=TRUE)
  migrations <- candidates[:MAX_CONCURRENT_MIGRATIONS]

  RETURN migrations
END PROCEDURE


PROCEDURE ESTIMATE-MIGRATION-COST(t, r_from, r_to)
  // Estimate the transient cost of migrating task t
  state_size <- t.checkpoint_size           // bytes
  bandwidth  <- LINK-BW(r_from, r_to)      // bytes/sec
  transfer_time <- state_size / bandwidth
  downtime_penalty <- transfer_time / t.deadline
  RETURN downtime_penalty
END PROCEDURE
```

**Time Complexity**: O(m * log m) dominated by sorting migration candidates.

---

## 8. Stage 7 -- PID Feedback Control

Apply a PID controller to fine-tune resource allocations based on observed
deviations from target utilization and latency.

```
PROCEDURE STAGE-7-FEEDBACK-ADJUST(S, migrations)
  INPUT:
    S          -- scheduling solution from Stage 5
    migrations -- approved migrations from Stage 6

  OUTPUT:
    S_final    -- adjusted scheduling solution with resource tuning

  // PID parameters (per resource type)
  K_p <- 0.5    // proportional gain
  K_i <- 0.1    // integral gain
  K_d <- 0.05   // derivative gain

  // Targets
  TARGET_UTIL <- 0.70       // 70% utilization target
  TARGET_LATENCY_RATIO <- 0.80  // 80% of deadline

  S_final <- COPY(S)

  FOR EACH resource r IN RESOURCES(S):
    // Utilization PID
    error_util <- TARGET_UTIL - r.current_utilization
    integral_util[r] <- integral_util[r] + error_util * dt
    derivative_util <- (error_util - prev_error_util[r]) / dt

    util_adjustment <- K_p * error_util
                     + K_i * integral_util[r]
                     + K_d * derivative_util

    // Anti-windup: clamp integral term
    integral_util[r] <- CLAMP(integral_util[r], -I_MAX, I_MAX)

    // Apply adjustment: scale CPU frequency / allocation
    r.cpu_allocation <- CLAMP(
      r.cpu_allocation * (1 + util_adjustment),
      r.cpu_min,
      r.cpu_max
    )

    prev_error_util[r] <- error_util
  END FOR

  // Apply migrations
  FOR EACH (task, r_from, r_to, _) IN migrations:
    INITIATE-LIVE-MIGRATION(task, r_from, r_to)
    S_final[task] <- r_to
  END FOR

  // Install updated flow rules in SDN switches
  INSTALL-FLOW-RULES(S_final)

  RETURN S_final
END PROCEDURE
```

**Time Complexity**: O(n) where n = |R|, since PID computation per resource
is O(1). Migration initiation is O(|migrations|) which is bounded by
MAX_CONCURRENT_MIGRATIONS (constant).

---

## Complexity Summary

| Stage | Algorithm                     | Time Complexity                        |
|-------|-------------------------------|----------------------------------------|
| 1     | LSTM Load Prediction          | O(m * H * hidden^2)                   |
| 2     | METIS Graph Partitioning      | O(\|E\| log\|E\| + \|V_b\|^2 * k)    |
| 3     | Candidate Filtering           | O(m * n)                               |
| 4     | NSGA-II Optimization          | O(G * P^2 * obj + G * P * m)          |
| 5     | Solution Selection            | O(\|pareto\| * obj)                    |
| 6     | Migration Decision            | O(m * log m)                           |
| 7     | PID Feedback Control          | O(n)                                   |

Where:
- m = number of tasks, n = number of resources
- H = LSTM lookback window, hidden = LSTM hidden size
- |E|, |V_b| = edges, boundary vertices in topology graph
- G = NSGA-II generations, P = population size, obj = number of objectives

The end-to-end scheduling pipeline runs in **O(G * P^2 * obj)** time
(dominated by NSGA-II non-dominated sorting), which is practical for
scheduling periods of 1--10 seconds with typical parameter values
(P = 100, G = 200, obj = 4).
