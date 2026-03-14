# SD-SCADA System Architecture

## Overview

SD-SCADA (Software-Defined Supervisory Control and Data Acquisition) is a
next-generation SCADA architecture that applies software-defined networking
(SDN) principles to industrial control systems. The system decouples the
control plane from the data plane, enabling dynamic workload scheduling,
adaptive resource allocation, and improved resilience for large-scale
cyber-physical systems.

```
+====================================================================+
|                      APPLICATION LAYER                              |
|  +-------------+  +----------------+  +-------------------------+  |
|  |  HMI / Web  |  |  Historian DB  |  |  Analytics & Alerting   |  |
|  +------+------+  +-------+--------+  +------------+------------+  |
|         |                 |                         |               |
+=========|=================|=========================|===============+
          |                 |                         |
+=========|=================|=========================|===============+
|         v                 v                         v               |
|                       CONTROL LAYER                                 |
|  +----------------------------------------------------------+      |
|  |              SD-SCADA Controller (Centralized)            |      |
|  |  +------------+  +-------------+  +------------------+   |      |
|  |  |  Scheduler  |  |   Topology  |  |  Policy Engine   |   |      |
|  |  |  Pipeline   |  |   Manager   |  |  (QoS / Safety)  |   |      |
|  |  +------+-----+  +------+------+  +--------+---------+   |      |
|  |         |               |                   |             |      |
|  |  +------v---------------v-------------------v---------+   |      |
|  |  |         Global State Database (In-Memory)          |   |      |
|  |  +----------------------------------------------------+   |      |
|  +----------------------------------------------------------+      |
|                                                                     |
+=========|=================|=========================|===============+
          |                 |                         |
+=========|=================|=========================|===============+
|         v                 v                         v               |
|                        DATA LAYER                                   |
|  +----------------+  +----------------+  +----------------------+  |
|  | Data Collector |  | Data Collector |  |   Data Collector     |  |
|  | (Edge Node 1)  |  | (Edge Node 2)  |  |   (Edge Node N)      |  |
|  +-------+--------+  +-------+--------+  +----------+-----------+  |
|          |                    |                      |              |
+=========|====================|======================|==============+
          |                    |                      |
+=========|====================|======================|==============+
|         v                    v                      v              |
|                      NETWORK LAYER                                 |
|  +----------------------------------------------------------+     |
|  |           Software-Defined Network Fabric                 |     |
|  |  +----------+  +----------+  +----------+  +----------+  |     |
|  |  | OVS / P4 |  | OVS / P4 |  | OVS / P4 |  | OVS / P4 |  |     |
|  |  | Switch 1 |  | Switch 2 |  | Switch 3 |  | Switch N |  |     |
|  |  +----------+  +----------+  +----------+  +----------+  |     |
|  +----------------------------------------------------------+     |
|                                                                    |
|  +----------------------------------------------------------+     |
|  |           Physical Plant / Field Devices                  |     |
|  |  [RTU] [PLC] [Sensor] [Actuator] [IED] [RTU] [PLC] ...   |     |
|  +----------------------------------------------------------+     |
+====================================================================+
```

## Layer Descriptions

### Application Layer

The Application Layer hosts all user-facing services and long-term data
storage components.

| Component            | Description                                              |
|----------------------|----------------------------------------------------------|
| HMI / Web Interface  | Real-time process visualization and operator controls.   |
| Historian Database    | Time-series storage for process variables and events.    |
| Analytics & Alerting  | Trend analysis, anomaly detection, alarm management.     |

Applications interact with the control layer exclusively through a
northbound REST/gRPC API. They never communicate directly with field
devices, preserving the separation of concerns.

### Control Layer

The Control Layer is the brain of SD-SCADA. It maintains a global view of
the entire system and makes all scheduling and routing decisions.

**SD-SCADA Controller** -- a logically centralized (but physically
distributable) controller that performs:

- **Scheduler Pipeline**: A 7-stage scheduling pipeline (see
  `algorithm_pseudocode.md`) that assigns SCADA workloads to edge compute
  nodes while satisfying real-time deadlines, energy budgets, and safety
  constraints.
- **Topology Manager**: Maintains an up-to-date graph model of the physical
  network, compute nodes, and field devices. Reacts to link failures and
  topology changes.
- **Policy Engine**: Enforces QoS policies (latency SLOs, bandwidth
  reservations) and safety constraints (redundancy requirements, fail-safe
  defaults).
- **Global State Database**: An in-memory store (e.g., Redis-backed) holding
  current resource utilization, flow tables, device states, and scheduling
  metadata. Provides sub-millisecond reads for the scheduler.

### Data Layer

The Data Layer consists of distributed **Edge Nodes** (also called Data
Collectors) deployed in proximity to field devices.

Each edge node:

1. Aggregates raw telemetry from nearby RTUs, PLCs, and sensors.
2. Performs local pre-processing (filtering, decimation, unit conversion).
3. Executes SCADA control tasks assigned by the controller (e.g., PID loops,
   interlock logic).
4. Reports resource utilization metrics back to the controller.

Edge nodes run a lightweight agent that receives scheduling directives from
the control layer over an encrypted southbound channel.

### Network Layer

The Network Layer provides programmable, deterministic connectivity using
software-defined networking principles.

- **SDN Switches** (Open vSwitch or P4-programmable switches) forward
  traffic according to flow rules installed by the controller.
- **Deterministic Networking**: Time-Sensitive Networking (TSN) or
  DetNet extensions ensure bounded latency for safety-critical flows.
- **Network Slicing**: Logically isolates control traffic, telemetry traffic,
  and best-effort management traffic.

Field devices (RTUs, PLCs, sensors, actuators, IEDs) sit at the lowest
level, connected to SDN switches via industrial Ethernet or fieldbus
gateways.

## Data Flow

The primary data flow through the system follows this path:

```
Field Device --> SDN Switch --> Edge Node --> (processed) --> SDN Switch
     |                                             |
     +------ telemetry ----------------------------+---> Controller
                                                         (state update)
```

1. **Telemetry Ingestion**: Field devices transmit process values at
   configured scan rates. SDN switches route telemetry to the assigned edge
   node according to flow rules.
2. **Edge Processing**: The edge node executes the assigned control logic
   (e.g., PID loop) and produces actuator commands and derived metrics.
3. **Command Egress**: Actuator commands are routed back through the SDN
   fabric to the target field device with guaranteed latency.
4. **State Reporting**: Edge nodes periodically report resource utilization
   and task completion metrics to the controller, which updates the global
   state database.
5. **Re-Scheduling**: The controller periodically re-evaluates the
   scheduling solution (or reacts to events such as node failures) and
   installs updated flow rules and task assignments.

## Communication Protocols

| Path                         | Protocol           | Purpose                        |
|------------------------------|--------------------|--------------------------------|
| Controller <-> Application   | gRPC / REST        | Northbound API                 |
| Controller <-> Edge Node     | gRPC (mTLS)        | Southbound control directives  |
| Controller <-> SDN Switch    | OpenFlow 1.5 / P4RT| Flow rule installation         |
| Edge Node <-> Field Device   | Modbus TCP / DNP3  | SCADA polling and commands     |
| Edge Node <-> Edge Node      | gRPC (mTLS)        | Task migration data transfer   |
| Controller <-> State DB      | Redis protocol     | State read/write               |

All controller-to-component channels use mutual TLS (mTLS) for
authentication and encryption.

## Deployment Models

SD-SCADA supports three deployment models:

1. **Centralized**: A single controller instance manages all edge nodes and
   switches. Suitable for small-to-medium installations (up to ~500 field
   devices).
2. **Hierarchical**: Regional controllers manage local clusters and report to
   a root controller. Suitable for geographically distributed installations.
3. **Federated**: Independent SD-SCADA domains coordinate through a
   cross-domain API for multi-utility or multi-site scenarios.

## Fault Tolerance

- **Controller Redundancy**: Active-standby controller pair with sub-second
  failover via Raft consensus on the state database.
- **Edge Node Failover**: The scheduler maintains a hot-standby assignment
  for each critical task. On edge node failure, traffic is rerouted within
  one scheduling period.
- **Network Resilience**: The topology manager pre-computes backup paths.
  SDN switches install fast-failover group tables for link failures.
- **Graceful Degradation**: If the controller becomes unreachable, edge
  nodes continue executing their last-known schedules until connectivity is
  restored.

## Security Considerations

- All control-plane communications are encrypted (mTLS).
- Role-based access control (RBAC) for the northbound API.
- Network micro-segmentation via SDN flow rules prevents lateral movement.
- Signed firmware updates for edge nodes and SDN switches.
- Intrusion detection via anomaly analysis on telemetry patterns.
