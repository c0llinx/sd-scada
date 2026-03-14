# Copyright 2024 SD-SCADA Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Scenario orchestrator for SD-SCADA simulation experiments.

Wires together the topology, compute nodes, SDN controller, SD-SCADA
controller, workload generator, event bus, metrics collection, and
failure injector into a fully configured :class:`SimEngine` ready to run.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from src.core.clock import SimClock
from src.core.config import FullConfig
from src.core.event_bus import EventBus
from src.core.metrics_collector import MetricsCollector
from src.compute.node import AcceleratorType, ComputeNode, NodeType
from src.network.topology import Topology
from src.scheduler.base_scheduler import BaseScheduler
from src.simulation.sim_compute import SimCompute
from src.simulation.sim_engine import SimEngine
from src.simulation.sim_hooks import SimHooks
from src.simulation.sim_network import SimNetwork

logger = logging.getLogger("sd_scada.simulation.scenario")


# ---------------------------------------------------------------------------
# Scheduler name to import path mapping
# ---------------------------------------------------------------------------

_SCHEDULER_REGISTRY: Dict[str, str] = {
    "sd_scada": "src.scheduler.proposed.sd_scada_scheduler.SDScadaScheduler",
    "round_robin": "src.scheduler.baselines.round_robin.RoundRobinScheduler",
    "weighted_round_robin": "src.scheduler.baselines.weighted_round_robin.WeightedRoundRobinScheduler",
    "least_loaded": "src.scheduler.baselines.least_loaded.LeastLoadedScheduler",
    "random": "src.scheduler.baselines.random_scheduler.RandomScheduler",
    "static_partition": "src.scheduler.baselines.static_partition.StaticPartitionScheduler",
    "edf_global": "src.scheduler.baselines.edf_global.EDFGlobalScheduler",
    "dqn_scheduler": "src.scheduler.baselines.dqn_scheduler.DQNScheduler",
    "kubernetes_hpa": "src.scheduler.baselines.kubernetes_hpa.KubernetesHPAScheduler",
    "traditional_scada": "src.scheduler.baselines.traditional_scada.TraditionalScadaScheduler",
}


class SimScenario:
    """Scenario orchestrator that builds and runs complete SD-SCADA simulations.

    Given a configuration dictionary (typically loaded from YAML via
    :func:`load_config`), the orchestrator:

    1. Builds the network topology (fat-tree, mesh, ring, or star).
    2. Creates compute nodes across edge, fog, and cloud tiers and
       attaches them to the topology.
    3. Creates an SDN controller for the topology.
    4. Instantiates the workload generator.
    5. Wires up the event bus and metrics collection hooks.
    6. Sets up the failure injector.
    7. Returns a fully configured :class:`SimEngine`.

    Args:
        config: Complete configuration dictionary. Can be a raw dict or
            a :class:`FullConfig` model converted via ``.model_dump()``.

    Example:
        >>> from src.core.config import load_config
        >>> cfg = load_config("configs/default.yaml")
        >>> scenario = SimScenario(cfg.model_dump())
        >>> engine = scenario.setup()
        >>> results = engine.run(duration_s=600, warmup_s=30)
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self._config: Dict[str, Any] = config
        self._topology: Optional[Topology] = None
        self._nodes: List[ComputeNode] = []
        self._engine: Optional[SimEngine] = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self, scheduler_name: str = "sd_scada", seed: int = 42) -> SimEngine:
        """Build and wire everything together into a configured SimEngine.

        Performs the complete setup sequence:

        1. Build topology from config (fat_tree/mesh/ring/star).
        2. Create compute nodes (edge/fog/cloud) and attach to topology.
        3. Create SDN controller.
        4. Create SD-SCADA controller.
        5. Create workload generator.
        6. Wire up event bus.
        7. Set up metrics collection hooks.
        8. Set up failure injector.
        9. Return configured SimEngine.

        Args:
            scheduler_name: Name of the scheduler to use. Must be a key
                in the scheduler registry or match a baseline name.
            seed: Random number generator seed for reproducibility.

        Returns:
            A fully configured :class:`SimEngine` ready for
            :meth:`SimEngine.run`.
        """
        rng = np.random.default_rng(seed)

        # -- 1. Build topology -----------------------------------------------
        self._topology = self._build_topology()

        # -- 2. Create compute nodes -----------------------------------------
        self._nodes = self._create_compute_nodes()

        # -- 3. Attach compute nodes to topology as hosts --------------------
        self._attach_nodes_to_topology()

        # -- 4. Precompute shortest paths ------------------------------------
        self._topology.precompute_paths()

        # -- 5. Create the scheduler -----------------------------------------
        scheduler = self.create_scheduler(scheduler_name)

        # -- 6. Create workload generator ------------------------------------
        workload_gen = self._create_workload_generator(rng)

        # -- 7. Create SimEngine and wire components -------------------------
        engine = SimEngine(config=self._config, rng_seed=seed)

        # -- 8. Create SimPy-level simulators --------------------------------
        network_cfg = self._config.get("network", {})
        link_cfg = network_cfg.get("link", {})
        tsn_cfg = network_cfg.get("tsn", {})

        sim_network = SimNetwork(
            env=engine.env,
            topology=self._topology,
            link_config=link_cfg,
            tsn_config=tsn_cfg,
            rng=rng,
        )

        sim_compute = SimCompute(
            env=engine.env,
            nodes=self._nodes,
            config=self._config.get("compute", {}),
            rng=rng,
        )

        # -- 9. Create state store -------------------------------------------
        from src.scada.state_store import StateStore
        state_store = StateStore()

        # -- 10. Wire everything into the engine -----------------------------
        engine.setup(
            topology=self._topology,
            nodes=self._nodes,
            scheduler=scheduler,
            workload_gen=workload_gen,
            sim_network=sim_network,
            sim_compute=sim_compute,
            state_store=state_store,
        )

        self._engine = engine

        logger.info(
            "Scenario setup complete: topology=%s, nodes=%d, scheduler=%s",
            self._config.get("network", {}).get("type", "fat_tree"),
            len(self._nodes),
            scheduler.get_name(),
        )

        return engine

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run_single(
        self,
        scheduler_name: str,
        trial_id: int,
        seed: int,
    ) -> Dict[str, Any]:
        """Set up a scenario with a specific scheduler and run it.

        This is a convenience method that performs the full setup-and-run
        lifecycle for a single (scheduler, trial) combination.

        Args:
            scheduler_name: Name of the scheduler to use.
            trial_id: Integer trial identifier for result tagging.
            seed: RNG seed for this trial.

        Returns:
            Dictionary with all simulation results including metrics,
            scheduler name, and trial ID.
        """
        engine = self.setup(scheduler_name=scheduler_name, seed=seed)

        exp_cfg = self._config.get("experiment", {})
        duration_s = float(exp_cfg.get("sim_duration_s", 600.0))
        warmup_s = float(exp_cfg.get("warmup_s", 30.0))

        results = engine.run(duration_s=duration_s, warmup_s=warmup_s)

        # Tag results with metadata.
        results["scheduler_name"] = scheduler_name
        results["trial_id"] = trial_id
        results["seed"] = seed

        # Export metrics to parquet if results directory is configured.
        results_dir = self._config.get("experiment", {}).get(
            "results_dir", "data/results"
        )
        try:
            parquet_path = engine.metrics.export_parquet(
                path=results_dir,
                trial_id=trial_id,
                scheduler_name=scheduler_name,
            )
            results["parquet_path"] = parquet_path
        except Exception as exc:
            logger.warning(
                "Failed to export Parquet for %s trial %d: %s",
                scheduler_name,
                trial_id,
                exc,
            )

        logger.info(
            "Trial %d complete: scheduler=%s, seed=%d, "
            "latency_p99=%.0f us, deadline_miss_ratio=%.4f",
            trial_id,
            scheduler_name,
            seed,
            results.get("latency_p99_us", 0.0),
            results.get("deadline_miss_ratio", 0.0),
        )

        return results

    # ------------------------------------------------------------------
    # Scheduler factory
    # ------------------------------------------------------------------

    @staticmethod
    def get_available_schedulers() -> List[str]:
        """Return the list of available scheduler names.

        Returns:
            Sorted list of scheduler name strings that can be passed
            to :meth:`create_scheduler`.
        """
        return sorted(_SCHEDULER_REGISTRY.keys())

    @staticmethod
    def create_scheduler(name: str) -> BaseScheduler:
        """Create a scheduler instance by name.

        Uses a lazy-import factory pattern to avoid importing all
        scheduler modules at startup.

        Args:
            name: Scheduler name (case-insensitive). Must match a key
                in the internal scheduler registry.

        Returns:
            An instantiated :class:`BaseScheduler` subclass.

        Raises:
            ValueError: If *name* is not a recognized scheduler.
            ImportError: If the scheduler module cannot be imported.
        """
        name_lower = name.lower().strip()
        if name_lower not in _SCHEDULER_REGISTRY:
            raise ValueError(
                f"Unknown scheduler: '{name}'. "
                f"Available: {sorted(_SCHEDULER_REGISTRY.keys())}"
            )

        import_path = _SCHEDULER_REGISTRY[name_lower]
        module_path, class_name = import_path.rsplit(".", 1)

        try:
            import importlib
            module = importlib.import_module(module_path)
            scheduler_cls = getattr(module, class_name)
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                f"Failed to import scheduler '{name}' from "
                f"'{import_path}': {exc}"
            ) from exc

        return scheduler_cls()

    # ------------------------------------------------------------------
    # Topology building
    # ------------------------------------------------------------------

    def _build_topology(self) -> Topology:
        """Build the network topology from configuration.

        Supports four topology types: ``fat_tree``, ``mesh``, ``ring``,
        and ``star``.

        Returns:
            A constructed :class:`Topology` instance.

        Raises:
            ValueError: If the topology type is unknown.
        """
        net_cfg = self._config.get("network", {})
        topo_type = net_cfg.get("type", "fat_tree").lower()

        topology = Topology()

        if topo_type == "fat_tree":
            num_edge = net_cfg.get("num_edge_switches", 16)
            num_agg = net_cfg.get("num_agg_switches", 8)
            num_core = net_cfg.get("num_core_switches", 4)
            topology.build_fat_tree(
                num_edge=num_edge,
                num_agg=num_agg,
                num_core=num_core,
            )
            logger.info(
                "Built fat-tree topology: %d edge, %d agg, %d core switches",
                num_edge,
                num_agg,
                num_core,
            )

        elif topo_type == "mesh":
            num_nodes = net_cfg.get("num_edge_switches", 16)
            topology.build_mesh(num_nodes=num_nodes)
            logger.info("Built mesh topology: %d nodes", num_nodes)

        elif topo_type == "ring":
            num_nodes = max(3, net_cfg.get("num_edge_switches", 16))
            topology.build_ring(num_nodes=num_nodes)
            logger.info("Built ring topology: %d nodes", num_nodes)

        elif topo_type == "star":
            num_nodes = net_cfg.get("num_edge_switches", 16)
            topology.build_star(num_nodes=num_nodes)
            logger.info("Built star topology: %d edge nodes", num_nodes)

        else:
            raise ValueError(
                f"Unknown topology type: '{topo_type}'. "
                "Supported: fat_tree, mesh, ring, star."
            )

        return topology

    # ------------------------------------------------------------------
    # Compute node creation
    # ------------------------------------------------------------------

    def _create_compute_nodes(self) -> List[ComputeNode]:
        """Create all compute nodes across edge, fog, and cloud tiers.

        Returns:
            List of :class:`ComputeNode` instances.
        """
        compute_cfg = self._config.get("compute", {})
        nodes: List[ComputeNode] = []

        # Edge nodes.
        num_edge = compute_cfg.get("num_edge_nodes", 32)
        edge_cfg = compute_cfg.get("edge", {})
        for i in range(num_edge):
            accel_str = edge_cfg.get("accelerator", "none").lower()
            accel = AcceleratorType(accel_str) if accel_str in [e.value for e in AcceleratorType] else AcceleratorType.NONE
            node = ComputeNode(
                node_id=f"edge_node_{i}",
                node_type=NodeType.EDGE,
                cpu_cores=edge_cfg.get("cpu_cores", 4),
                cpu_freq_ghz=float(edge_cfg.get("cpu_freq_ghz", 2.0)),
                memory_gb=float(edge_cfg.get("memory_gb", 8)),
                accelerator=accel,
                gpu_tflops=float(edge_cfg.get("gpu_tflops", 0) or 0),
            )
            nodes.append(node)

        # Fog nodes.
        num_fog = compute_cfg.get("num_fog_nodes", 8)
        fog_cfg = compute_cfg.get("fog", {})
        for i in range(num_fog):
            accel_str = fog_cfg.get("accelerator", "gpu").lower()
            accel = AcceleratorType(accel_str) if accel_str in [e.value for e in AcceleratorType] else AcceleratorType.GPU
            node = ComputeNode(
                node_id=f"fog_node_{i}",
                node_type=NodeType.FOG,
                cpu_cores=fog_cfg.get("cpu_cores", 16),
                cpu_freq_ghz=float(fog_cfg.get("cpu_freq_ghz", 3.0)),
                memory_gb=float(fog_cfg.get("memory_gb", 64)),
                accelerator=accel,
                gpu_tflops=float(fog_cfg.get("gpu_tflops", 10.0) or 0),
            )
            nodes.append(node)

        # Cloud nodes.
        num_cloud = compute_cfg.get("num_cloud_nodes", 4)
        cloud_cfg = compute_cfg.get("cloud", {})
        for i in range(num_cloud):
            accel_str = cloud_cfg.get("accelerator", "gpu").lower()
            accel = AcceleratorType(accel_str) if accel_str in [e.value for e in AcceleratorType] else AcceleratorType.GPU
            node = ComputeNode(
                node_id=f"cloud_node_{i}",
                node_type=NodeType.CLOUD,
                cpu_cores=cloud_cfg.get("cpu_cores", 64),
                cpu_freq_ghz=float(cloud_cfg.get("cpu_freq_ghz", 3.5)),
                memory_gb=float(cloud_cfg.get("memory_gb", 256)),
                accelerator=accel,
                gpu_tflops=float(cloud_cfg.get("gpu_tflops", 100.0) or 0),
            )
            nodes.append(node)

        logger.info(
            "Created %d compute nodes: %d edge, %d fog, %d cloud",
            len(nodes),
            num_edge,
            num_fog,
            num_cloud,
        )

        return nodes

    def _attach_nodes_to_topology(self) -> None:
        """Attach compute nodes to the network topology as hosts.

        Edge nodes are distributed across edge switches. Fog and cloud
        nodes are attached to aggregation and core switches respectively.
        """
        if self._topology is None:
            return

        switches = self._topology.get_switches()
        if not switches:
            return

        # Categorize switches by type.
        edge_switches = [s for s in switches if "edge" in s or "mesh" in s or "ring" in s or "star_" in s]
        agg_switches = [s for s in switches if "agg" in s]
        core_switches = [s for s in switches if "core" in s and "star_core" not in s]

        # If no tier-specific switches, use all switches.
        if not edge_switches:
            edge_switches = switches
        if not agg_switches:
            agg_switches = switches
        if not core_switches:
            core_switches = switches

        # Default link attributes for host connections.
        link_attrs: Dict[str, Any] = {
            "bandwidth_mbps": 10000.0,  # 10 Gbps host-to-switch
            "base_latency_us": 5.0,
            "jitter_std_us": 1.0,
            "loss_rate": 0.0,
        }

        for node in self._nodes:
            if node.node_type == NodeType.EDGE:
                # Attach to edge switches (round-robin).
                sw = edge_switches[hash(node.node_id) % len(edge_switches)]
            elif node.node_type == NodeType.FOG:
                # Attach to aggregation switches.
                sw = agg_switches[hash(node.node_id) % len(agg_switches)]
            else:
                # Cloud nodes attach to core switches.
                sw = core_switches[hash(node.node_id) % len(core_switches)]

            try:
                self._topology.add_host(node.node_id, sw, link_attrs)
            except (KeyError, Exception) as exc:
                logger.warning(
                    "Could not attach node %s to switch %s: %s",
                    node.node_id,
                    sw,
                    exc,
                )

    # ------------------------------------------------------------------
    # Workload generator creation
    # ------------------------------------------------------------------

    def _create_workload_generator(
        self, rng: np.random.Generator,
    ) -> Any:
        """Create and return a WorkloadGenerator instance.

        Args:
            rng: NumPy random number generator.

        Returns:
            A :class:`WorkloadGenerator` instance configured from the
            workload section of the config.
        """
        from src.workload.workload_generator import WorkloadGenerator

        workload_cfg = self._config.get("workload", {})
        return WorkloadGenerator(config=workload_cfg, rng=rng)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def topology(self) -> Optional[Topology]:
        """The network topology, or ``None`` if not yet built."""
        return self._topology

    @property
    def nodes(self) -> List[ComputeNode]:
        """List of all compute nodes."""
        return self._nodes

    @property
    def engine(self) -> Optional[SimEngine]:
        """The simulation engine, or ``None`` if not yet set up."""
        return self._engine

    def __repr__(self) -> str:
        topo_type = self._config.get("network", {}).get("type", "unknown")
        return (
            f"SimScenario(topology={topo_type}, "
            f"nodes={len(self._nodes)}, "
            f"setup={'yes' if self._engine is not None else 'no'})"
        )
