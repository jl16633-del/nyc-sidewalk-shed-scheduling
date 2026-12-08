# Scheduling Façade Repairs to Reduce Sidewalk Shed Occupation in NYC

**Jiayan Li** · Applied Research in Discrete Optimization · Fall 2026

## Overview

This project studies how to schedule façade repairs across multiple NYC buildings when the number of available construction crews is limited. The objective is to minimize total weighted completion time, where shed length determines each building's weight.

I compare two MIP formulations (time-indexed and pairwise sequencing), Lagrangian relaxation, and three priority-based heuristics (AGE, LEN, and WSPT).

## Repository Structure

- `data_cleaning.py`, `instance_generation.py`: Data processing and instance generation.
- `time_indexed.py`, `pairwise_sequencing.py`: MIP and LP formulations.
- `lagrangian.py`: Lagrangian relaxation and schedule recovery.
- `heuristic.py`: Priority-based scheduling heuristics.
- `run_experiment.py`: Main experiment driver.
- `utils.py`, `test_utils.py`: Supporting functions and tests.
- `visualization.py`: Generate figures from experimental results.
- `instances/`: 19 experimental instances.
- `results/`: Experimental results, schedules, and convergence history.
- `figures/`: Generated figures.

## Setup

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A valid Gurobi license is required to run the optimization models.

## Running the Experiments

To regenerate the data and instances:

```bash
python data_cleaning.py
python instance_generation.py
```

To run the experiments from scratch, move the existing results directory first, since the experiment driver supports checkpointing and resumes completed runs:

```bash
mv results results_backup
python run_experiment.py
```

To generate the figures:

```bash
python visualization.py
```

The experiments cover 19 instances and 132 method runs. The solver time limit is 300 seconds, with a maximum of 2,000 iterations for the Lagrangian method. Random seeds are fixed for reproducibility.

## Data

The input data come from NYC Department of Buildings sidewalk shed records and NYCHA residential addresses, both dated November 3, 2026. Repair durations, release dates, and crew capacities are simulated, as these are not available in the original records.

See the accompanying project report for data sources, modeling details, and references.
