<!--
Copyright 2024 SD-SCADA Authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# SD-SCADA Workload

A workload generation, scheduling, and simulation framework for **Software-Defined SCADA** (SD-SCADA) systems. This project provides discrete-event simulation tooling to evaluate scheduling algorithms for real-time industrial control workloads running on shared, software-defined infrastructure.

## Description

SD-SCADA Workload enables researchers and practitioners to:

- **Generate** realistic SCADA workload traces with configurable timing constraints, criticality levels, and resource demands.
- **Simulate** software-defined SCADA network and compute infrastructure using SimPy-based discrete-event simulation.
- **Schedule** workloads across heterogeneous edge/fog/cloud nodes using both baseline and proposed scheduling algorithms.
- **Evaluate** scheduling performance with metrics including deadline miss rate, end-to-end latency, resource utilization, and safety constraint violations.
- **Visualize** results through automated plotting notebooks and scripts.

## Setup

### Prerequisites

- Python >= 3.10
- pip

### Installation

Clone the repository and install dependencies:

```bash
git clone <repository-url>
cd sd-scada-workload

# Install runtime dependencies
make install

# Or install with development tools (testing, linting, formatting)
make install-dev
```

### Manual Installation

```bash
pip install -r requirements.txt
pip install -e .

# For development
pip install -r requirements-dev.txt
pip install -e ".[dev]"
```

## Quickstart

1. **Install the project:**

   ```bash
   make install-dev
   ```

2. **Run the test suite** to verify everything is working:

   ```bash
   make test
   ```

3. **Run a sample experiment:**

   ```bash
   python scripts/run_baseline.py --config configs/sample.yaml
   ```

4. **Generate figures** from the results:

   ```bash
   make plot
   ```

## Project Structure

```
sd-scada-workload/
|-- configs/              # YAML experiment configuration files
|-- data/
|   |-- traces/           # Workload trace data (generated or imported)
|   |-- topologies/       # Network topology definitions
|   |-- results/          # Experiment output (auto-generated, git-ignored)
|-- docs/                 # Additional documentation
|-- notebooks/
|   |-- helpers/          # Shared notebook utility functions
|   |-- output/           # Generated figures and tables
|-- scripts/              # Experiment runner and plotting scripts
|-- src/
|   |-- core/             # Core abstractions (tasks, resources, metrics)
|   |-- network/          # Network topology and communication models
|   |-- scada/            # SCADA-specific system models
|   |-- workload/         # Workload generation and trace replay
|   |-- scheduler/
|   |   |-- proposed/     # Proposed scheduling algorithms
|   |   |-- baselines/    # Baseline scheduling algorithms
|   |   |-- common/       # Shared scheduler utilities
|   |-- compute/          # Compute node and resource models
|   |-- physical_ai/      # Physical-AI integration layer
|   |-- simulation/       # SimPy simulation engine and environment
|   |-- utils/            # General-purpose utilities
|-- tests/                # Unit and integration tests
|-- pyproject.toml        # Project metadata and tool configuration
|-- Makefile              # Build, test, and experiment automation
|-- requirements.txt      # Pinned runtime dependencies
|-- requirements-dev.txt  # Pinned development dependencies
|-- LICENSE               # Apache License 2.0
```

## Running Experiments

Experiments are driven by YAML configuration files in `configs/` and executed via scripts in `scripts/`.

```bash
# Run all experiments
make experiments

# Run a specific experiment script
python scripts/run_proposed.py --config configs/experiment_a.yaml

# Run with custom parameters
python scripts/run_baseline.py \
    --config configs/experiment_a.yaml \
    --seed 42 \
    --output data/results/experiment_a/
```

Results are written to `data/results/` in CSV and Parquet formats.

## Generating Figures

Figures and tables are produced by Jupyter notebooks in `notebooks/` and plotting scripts in `scripts/`.

```bash
# Generate all figures
make plot

# Run a specific notebook
jupyter nbconvert --to notebook --execute notebooks/fig_latency.ipynb

# Run a plotting script directly
python scripts/plot_comparison.py --results data/results/
```

Output figures are saved to `notebooks/output/`.

## Development

```bash
# Format code
make format

# Run linters (pylint, mypy, black --check, isort --check)
make lint

# Run tests
make test

# Run tests with coverage report
make test-cov

# Clean build artifacts
make clean
```

## Citation

If you use this software in your research, please cite:

```bibtex
@inproceedings{sdscada2024,
  title     = {SD-SCADA Workload: A Simulation Framework for Software-Defined SCADA Scheduling},
  author    = {SD-SCADA Authors},
  booktitle = {TODO: Conference/Journal Name},
  year      = {2024},
  note      = {TODO: Add publication details}
}
```

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
