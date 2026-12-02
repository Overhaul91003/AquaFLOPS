# Data Center Water Consumption Evaluation Pipeline (OpenDC 3)

A trace-driven simulation and post-processing pipeline for evaluating multi-year (2020–2025) operational water footprints of cloud and HPC/AI data centers at daily granularity. **OpenDC 3** simulates IT compute execution, power draw, and fault recovery, while **`water_pipeline.py`** applies *ThirstyFLOPS* and *WaterSplit* mathematical models to compute direct cooling water, indirect grid water, scarcity-weighted impact, task completion rates, and liters per completed task.

---

## Repository Structure

```text
DC_Water_Consumption/
├── experiment.json                 # Baseline: DC-linear vs. DC-sqrt (2020–2025 daily)
├── exp_workloads.json              # Sweep: workload intensity, OOM/overload, DAGs, scaling
├── exp_failures.json               # Sweep: multi-scale outages, checkpointing, retry limits
├── topologies/                     # Server/cluster hardware & power models (linear, sqrt)
├── workloads/                      # Modular OpenDC trace workload definitions
├── failures/                       # Inline-trace failure timelines (minor to 36h rare outages)
├── exports/                        # Daily (24-hour) Parquet export configuration
├── generate_five_year_trace.py     # Generates baseline 5-year trace (traces/5yr-workload-2020-2025)
├── generate_workloads.py           # Generates 5 multi-phase, DAG, and overload traces
├── water_pipeline.py               # Post-processes all OpenDC outputs into water footprint CSVs
├── test_water_pipeline.py          # Unit tests for water model math & unit consistency
├── inspect_output.py               # Quick Parquet inspection utility
├── traces/                         # (Generated) Input Parquet traces for OpenDC
├── output/                         # (Generated) Raw OpenDC simulation outputs & trackr.json
└── results/                        # (Generated) Summary & daily water footprint CSV reports
```

---

## Prerequisites

* **Java 21 (JDK 21):** Required to build and run the OpenDC 3 CLI cleanly via Gradle.
* **Python 3.10–3.13** (or Conda) with:
  * `pandas`
  * `numpy`
  * `pyarrow`

---

## 1. Environment Setup

### Build the OpenDC 3 CLI
Point `JAVA_HOME` to your JDK 21 installation and build the CLI distribution:

```bash
cd DC_Water_Consumption

# macOS (adjust path for Linux/Windows)
export JAVA_HOME=$(/usr/libexec/java_home -v 21)
export PATH="$JAVA_HOME/bin:$PATH"

./gradlew :opendc-cli:installDist
```

Create a shell alias for convenience:

```bash
OPENDC_BIN=$(find "$PWD/opendc-cli/build/install" -name "opendc" -type f | head -n 1)
alias opendc="$OPENDC_BIN"
```

*(To persist the alias across terminal sessions, add `alias opendc="<path-to-bin/opendc>"` to `~/.zshrc` or `~/.bashrc` and run `source ~/.zshrc`.)*

### Install Python Dependencies
```bash
python3 -m pip install pandas numpy pyarrow
```
*(Or with Conda: `conda install -y pandas numpy pyarrow`)*

---

## 2. Generate 5-Year Workload Traces (Python)

Generate the deterministic Parquet traces in `traces/` before running OpenDC:

```bash
# Baseline 5-year trace (used by experiment.json)
python3 generate_five_year_trace.py

# Multi-profile traces: low/high intensity, OOM overload, large/long jobs, and DAG pipelines
# (used by exp_workloads.json and exp_failures.json)
python3 generate_workloads.py
```

---

## 3. Validate and Run OpenDC 3 Experiments

Validate all three experiment configurations:

```bash
opendc --strict validate experiment.json
opendc --strict validate exp_workloads.json
opendc --strict validate exp_failures.json
```

Run the simulations (raw Parquet outputs are written to `output/<experiment-name>/raw-output/<scenario-id>/seed=<n>/`):

```bash
# 1. Baseline power model comparison (DC-linear vs. DC-sqrt)
opendc run experiment.json -o output

# 2. Workload intensity, task size, overload, scaling, and DAG sweep
opendc run exp_workloads.json -o output

# 3. Failure injection, checkpointing, and retry limit sweep
opendc run exp_failures.json -o output
```

---

## 4. Run Water Post-Processing & Verification (Python)

Once OpenDC finishes writing to `output/`, run the post-processing pipeline:

```bash
python3 water_pipeline.py
```

### Generated Reports (`results/`)
* **`results/<experiment-name>/summary_5yr.csv`**: Total IT energy (kWh), completed/terminated tasks, completion rate (%), direct/indirect/total water (L), indirect share (%), liters per completed task, and scarcity-weighted water across all scenarios and regions.
* **`results/<experiment-name>/annual_breakdown.csv`**: Year-over-year (2020–2025) energy and water consumption breakdown per scenario and region.

### Optional: Unit Tests & Output Inspection
```bash
python3 test_water_pipeline.py
python3 inspect_output.py
```

---

## End-to-End Quick Run

```bash
python3 generate_five_year_trace.py && \
python3 generate_workloads.py && \
opendc run experiment.json -o output && \
opendc run exp_workloads.json -o output && \
opendc run exp_failures.json -o output && \
python3 water_pipeline.py
```

---

## Troubleshooting

* **`ImportError: Unable to find a usable engine; tried using: 'pyarrow'`**
  Your active `python3` does not have `pyarrow` installed (common on newer releases like Python 3.15). Run the scripts with your Conda Python instead:
  ```bash
  $(conda info --base)/bin/python water_pipeline.py
  ```
* **`ERROR: JAVA_HOME is set to an invalid directory`**
  List installed JDKs on macOS with `/usr/libexec/java_home -V` and export the JDK 21 path before running `./gradlew`.
* **`opendc: command not found` in a new terminal**
  Add the `alias opendc="..."` line from Step 1 to `~/.zshrc` (or `~/.bashrc`) and run `source ~/.zshrc`.
* **Zsh error `command not found: #` when pasting commands**
  Enable interactive comments in Zsh once:
  ```bash
  echo 'setopt INTERACTIVE_COMMENTS' >> ~/.zshrc && source ~/.zshrc
  ```