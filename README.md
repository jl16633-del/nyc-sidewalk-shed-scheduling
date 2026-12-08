# Scheduling Façade Repairs to Reduce Sidewalk Shed Occupation in NYC

Jiayan Li — Applied Research in Discrete Optimization, Fall 2026.

This project studies nonpreemptive façade repair scheduling with limited identical crews, release dates, and shed-length weights. The optimization objective is total weighted completion time; a fixed post-repair clearance delay adds a schedule-independent constant to future shed-foot-months.

## Repository contents

| File or directory | Purpose |
| --- | --- |
| `Active_Sheds2.csv`, `NYCHA_Residential_Addresses_20261103.csv` | Input snapshots of NYC DOB active sidewalk sheds and NYCHA residential addresses (November 3, 2026). |
| `data_cleaning.py` | Match records by BIN, filter Local Law 11 records and aggregate by building. |
| `cleaned_ll11_*.csv` | Cleaned permit- and building-level datasets. |
| `instance_generation.py`, `instances/` | Reproducible instance generation and 19 saved experimental instances, including the manifest. |
| `utils.py`, `test_utils.py` | Instance loading, objective and feasibility checks, and smoke tests. |
| `heuristic.py` | AGE, LEN and WSPT list scheduling. |
| `time_indexed.py`, `pairwise_sequencing.py` | Time-indexed and pairwise-sequencing MIP and LP formulations. |
| `lagrangian.py` | Lagrangian relaxation, multiplier updates and feasible schedule recovery. |
| `run_experiment.py` | Main experiment driver, with checkpoint/resume support. |
| `results/` | Original experiment outputs: summary, schedules and LR convergence history. |
| `visualization.py`, `figures/` | Figure generation and original figures. |
| `lr_test_history.csv` | Supplementary LR test history, not required for main experiments. |

## Setup

Run commands from the repository root. The original archive contains Python 3.13 bytecode; Python 3.13 is a reasonable starting point. Install dependencies in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Gurobi requires a suitable license for the larger MIP/LP instances. Obtain and configure your own license; no license credentials are included. Exact original package versions should be recorded from the author's experimental environment; the dependency list is not a version lock.

## Reproduce the main results

To regenerate inputs (optional because the generated instances are included):

```bash
python data_cleaning.py
python instance_generation.py
python test_utils.py
```

The parameter seed is 42 and sampling seeds are 101, 102, 103. Repair processing times and release dates are simulated, not observed repair plans. Capacity scenarios and clearance delays are defined in `instance_generation.py`.

To regenerate figures from the supplied original results:

```bash
python visualization.py
```

To recompute the optimization experiments from scratch, first move the existing results directory to a new, unused backup name. Otherwise the experiment driver will resume and skip completed instances.

```bash
mv results results_original
python run_experiment.py
python visualization.py
```

The driver creates a new `results/` directory and writes three CSVs. Interrupted experiments can be resumed by running the same command again. The solver time limit is 300 seconds, the LR iteration limit is 2,000, and pairwise formulations are used on scalability instances with at most 50 buildings. Gurobi uses one thread, seed 42 and MIP relative gap tolerance 1e-4. The supplied results contain 132 method runs across 19 instances. Runtimes and time-limited solver outcomes may vary with hardware, software and licensing.

## Data and references

The observed inputs come from NYC Department of Buildings active sidewalk shed records and NYCHA residential addresses. The repair durations, release dates and crew capacities are scenario assumptions. Refer to the accompanying course report for full source citations, modeling assumptions and limitations. Related scheduling literature includes Kramer et al. (2020), DOI: 10.1016/j.cor.2020.105018, and Belouadah and Potts (1994), DOI: 10.1016/0166-218X(92)00176-U.
