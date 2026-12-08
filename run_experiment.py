
import numpy as np
import pandas as pd
import time
from pathlib import Path

from utils import load_instance

from heuristic import list_scheduling

from time_indexed import (
    solve_ti_lp,
    solve_ti_mip
)

from pairwise_sequencing import (
    solve_ps_lp,
    solve_ps_mip
)

from lagrangian import solve_lr


# ============================================================
# 1. Experiment settings
# ============================================================

ROOT = Path(__file__).resolve().parent

INSTANCE_DIR = ROOT / "instances"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(exist_ok=True)

TIME_LIMIT = 300

LR_MAX_ITERATIONS = 2000

PS_MAX_N = 50

TOL = 1e-5


# ============================================================
# 2. Extract experiment results
# ============================================================

def collect_result(meta, result):

    return {
        "instance_id": meta["instance_id"],
        "experiment": meta["experiment"],
        "sampling_seed": meta["sampling_seed"],
        "capacity_scenario": meta["capacity_scenario"],
        "n": meta["n"],
        "m": meta["m"],
        "H": meta["H"],

        "method": result["method"],
        "status": result.get("status", "FEASIBLE"),

        "objective": result.get("objective"),
        "lower_bound": result.get("lower_bound"),
        "upper_bound": (
            result.get("objective")
            if result.get("feasible") is True
            else None
        ),

        "gap": result.get("gap"),

        "runtime": result.get("runtime"),
        "solver_runtime": result.get("solver_runtime"),
        "build_time": result.get("build_time"),

        "num_vars": result.get("num_vars"),
        "num_constraints": result.get("num_constraints"),
        "nodes": result.get("nodes"),

        "iterations": result.get("iterations"),
        "initial_upper_bound": result.get(
            "initial_upper_bound"
        ),
        "initial_method": result.get("initial_method"),

        "feasible": result.get("feasible"),
        "makespan": result.get("makespan")
    }


# ============================================================
# 3. Extract individual building schedules
# ============================================================

def collect_schedule(meta, instance, result):

    S = result.get("S")

    if S is None:
        return []

    C = S + instance["p"]

    crew_assignment = result.get("crew_assignment")

    rows = []

    for i in range(instance["n"]):

        rows.append({
            "instance_id": meta["instance_id"],
            "experiment": meta["experiment"],
            "capacity_scenario": meta["capacity_scenario"],
            "method": result["method"],

            "job_id": i + 1,
            "BIN": instance["BIN"][i],

            "w": instance["w"][i],
            "a": instance["a"][i],
            "p": instance["p"][i],
            "r": instance["r"][i],
            "d": instance["d"][i],

            "start_time": S[i],
            "completion_time": C[i],
            "removal_time": C[i] + instance["d"][i],

            "crew": (
                int(crew_assignment[i]) + 1
                if crew_assignment is not None
                else None
            ),

            "weighted_completion": (
                instance["w"][i] * C[i]
            ),

            "waiting_time": (
                S[i] - instance["r"][i]
            )
        })

    return rows


# ============================================================
# 4. Extract LR convergence history
# ============================================================

def collect_lr_history(meta, result):

    if result["method"] != "LR":
        return []

    rows = []

    for record in result["history"]:

        rows.append({
            "instance_id": meta["instance_id"],
            "experiment": meta["experiment"],
            "capacity_scenario": meta["capacity_scenario"],
            "n": meta["n"],
            "m": meta["m"],
            **record
        })

    return rows


# ============================================================
# 5. Validate mathematical relationships
# ============================================================

def validate_results(results):

    by_method = {
        result["method"]: result
        for result in results
    }

    # Collect valid lower bounds

    lower_bounds = [
        result["lower_bound"]
        for result in results
        if result.get("lower_bound") is not None
        and np.isfinite(result["lower_bound"])
    ]

    # Collect feasible upper bounds

    upper_bounds = [
        result["objective"]
        for result in results
        if result.get("feasible") is True
        and result.get("objective") is not None
    ]

    assert upper_bounds, "No feasible solution found."

    best_UB = min(upper_bounds)

    best_LB = (
        max(lower_bounds)
        if lower_bounds
        else None
    )

    # All valid lower bounds must be <= all feasible UBs

    if best_LB is not None:

        assert best_LB <= best_UB + TOL, (
            f"Inconsistent bounds: "
            f"LB = {best_LB}, UB = {best_UB}"
        )

    # Verify LR lower bound against optimal TI-LP bound

    ti_lp = by_method.get("TI-LP")
    lr = by_method.get("LR")

    if (
        ti_lp is not None
        and lr is not None
        and ti_lp["status"] == "OPTIMAL"
        and lr.get("lower_bound") is not None
    ):

        assert (
            lr["lower_bound"]
            <= ti_lp["objective"] + TOL
        ), "LR bound exceeds TI-LP bound."

    # Verify LR maintains or improves its initial UB

    if lr is not None:

        assert (
            lr["objective"]
            <= lr["initial_upper_bound"] + TOL
        )

        history = lr["history"]

        if len(history) > 1:

            lb_history = np.array([
                row["lower_bound"]
                for row in history
            ])

            ub_history = np.array([
                row["upper_bound"]
                for row in history
            ])

            assert np.all(
                np.diff(lb_history) >= -TOL
            ), "LR lower bound is not monotonic."

            assert np.all(
                np.diff(ub_history) <= TOL
            ), "LR upper bound is not monotonic."

    # Verify that TI and PS bounds are consistent

    ti_mip = by_method.get("TI-MIP")
    ps_mip = by_method.get("PS-MIP")

    if ti_mip is not None and ps_mip is not None:

        for first, second in [
            (ti_mip, ps_mip),
            (ps_mip, ti_mip)
        ]:

            if (
                first.get("lower_bound") is not None
                and second.get("objective") is not None
            ):

                assert (
                    first["lower_bound"]
                    <= second["objective"] + TOL
                ), "TI and PS bounds are inconsistent."

    return best_LB, best_UB


# ============================================================
# 6. Solve a single instance
# ============================================================

def run_instance(meta):

    instance_path = INSTANCE_DIR / meta["file"]

    instance = load_instance(instance_path)

    n = instance["n"]
    m = instance["m"]
    H = instance["H"]

    print("\n" + "=" * 75)
    print("Instance:", meta["instance_id"])
    print(f"n = {n}, m = {m}, H = {H}")
    print("=" * 75)

    # Define methods

    methods = [

        (
            "AGE",
            lambda: list_scheduling(instance, "AGE")
        ),

        (
            "LEN",
            lambda: list_scheduling(instance, "LEN")
        ),

        (
            "WSPT",
            lambda: list_scheduling(instance, "WSPT")
        ),

        (
            "TI-LP",
            lambda: solve_ti_lp(
                instance,
                time_limit=TIME_LIMIT
            )
        ),

        (
            "TI-MIP",
            lambda: solve_ti_mip(
                instance,
                time_limit=TIME_LIMIT
            )
        ),

        (
            "LR",
            lambda: solve_lr(
                instance,
                max_iterations=LR_MAX_ITERATIONS,
                time_limit=TIME_LIMIT,
                verbose=False
            )
        )
    ]

    # PS only for small scalability instances

    if (
        meta["experiment"] == "scalability"
        and n <= PS_MAX_N
    ):

        methods.extend([

            (
                "PS-LP",
                lambda: solve_ps_lp(
                    instance,
                    time_limit=TIME_LIMIT
                )
            ),

            (
                "PS-MIP",
                lambda: solve_ps_mip(
                    instance,
                    time_limit=TIME_LIMIT
                )
            )
        ])

    # Run all selected methods

    results = []

    for name, solver in methods:

        print(f"\nRunning {name}...", flush=True)

        result = solver()

        results.append(result)

        objective = result.get("objective")
        lower_bound = result.get("lower_bound")
        runtime = result.get("runtime")

        objective_text = (
            f"{objective:,.2f}"
            if objective is not None
            else "N/A"
        )

        bound_text = (
            f"{lower_bound:,.2f}"
            if lower_bound is not None
            else "N/A"
        )

        print(
            f"{name:8s} | "
            f"Obj = {objective_text:>14s} | "
            f"LB = {bound_text:>14s} | "
            f"Time = {runtime:8.4f}s | "
            f"{result.get('status', 'FEASIBLE')}",
            flush=True
        )

    # Validate results

    best_LB, best_UB = validate_results(results)

    print("\nInstance validation passed.")

    print("Best known lower bound:", best_LB)
    print("Best known upper bound:", best_UB)

    # Collect output rows

    summary_rows = []
    schedule_rows = []
    history_rows = []

    for result in results:

        summary_rows.append(
            collect_result(meta, result)
        )

        schedule_rows.extend(
            collect_schedule(meta, instance, result)
        )

        history_rows.extend(
            collect_lr_history(meta, result)
        )

    return summary_rows, schedule_rows, history_rows


# ============================================================
# 7. Save results
# ============================================================

def save_results(
    summary_rows,
    schedule_rows,
    history_rows
):

    pd.DataFrame(summary_rows).to_csv(
        RESULT_DIR / "experiment_results.csv",
        index=False
    )

    pd.DataFrame(schedule_rows).to_csv(
        RESULT_DIR / "schedules.csv",
        index=False
    )

    pd.DataFrame(history_rows).to_csv(
        RESULT_DIR / "lr_convergence.csv",
        index=False
    )


# ============================================================
# 8. Main experiment loop
# ============================================================


def main():

    start_time = time.perf_counter()

    manifest = pd.read_csv(
        INSTANCE_DIR / "instance_manifest.csv"
    )

    manifest = manifest.sort_values(
        ["experiment", "n", "instance_id"],
        ascending=[False, True, True]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Load previously saved results
    # --------------------------------------------------------

    summary_path = RESULT_DIR / "experiment_results.csv"
    schedule_path = RESULT_DIR / "schedules.csv"
    history_path = RESULT_DIR / "lr_convergence.csv"

    paths = [
        summary_path,
        schedule_path,
        history_path
    ]

    if all(path.exists() for path in paths):

        summary_rows = pd.read_csv(
            summary_path
        ).to_dict("records")

        schedule_rows = pd.read_csv(
            schedule_path,
            dtype={"BIN": str}
        ).to_dict("records")

        history_rows = pd.read_csv(
            history_path
        ).to_dict("records")

    elif any(path.exists() for path in paths):

        raise RuntimeError(
            "Incomplete checkpoint files. "
            "Check the results directory."
        )

    else:

        summary_rows = []
        schedule_rows = []
        history_rows = []

    # --------------------------------------------------------
    # Identify completed instances
    # --------------------------------------------------------

    completed = set()

    for _, meta in manifest.iterrows():

        instance_id = meta["instance_id"]

        expected_methods = {
            "AGE", "LEN", "WSPT",
            "TI-LP", "TI-MIP", "LR"
        }

        if (
            meta["experiment"] == "scalability"
            and meta["n"] <= PS_MAX_N
        ):

            expected_methods.update({
                "PS-LP", "PS-MIP"
            })

        saved_methods = {
            row["method"]
            for row in summary_rows
            if row["instance_id"] == instance_id
        }

        has_schedule = any(
            row["instance_id"] == instance_id
            for row in schedule_rows
        )

        has_history = any(
            row["instance_id"] == instance_id
            for row in history_rows
        )

        if (
            expected_methods.issubset(saved_methods)
            and has_schedule
            and has_history
        ):

            completed.add(instance_id)

    # Remove any incomplete instance records

    summary_rows = [
        row for row in summary_rows
        if row["instance_id"] in completed
    ]

    schedule_rows = [
        row for row in schedule_rows
        if row["instance_id"] in completed
    ]

    history_rows = [
        row for row in history_rows
        if row["instance_id"] in completed
    ]

    # --------------------------------------------------------
    # Resume experiments
    # --------------------------------------------------------

    total_instances = len(manifest)

    print("Number of instances:", total_instances)
    print("Previously completed:", len(completed))
    print("Remaining:", total_instances - len(completed))
    print("Solver time limit:", TIME_LIMIT)
    print("LR iteration limit:", LR_MAX_ITERATIONS)
    print("PS maximum instance size:", PS_MAX_N)

    for index, meta in manifest.iterrows():

        instance_id = meta["instance_id"]

        if instance_id in completed:

            print(
                f"Skipping {instance_id}: "
                f"already completed."
            )

            continue

        print(
            f"\nProgress: "
            f"{index + 1}/{total_instances}",
            flush=True
        )

        summaries, schedules, histories = run_instance(
            meta
        )

        summary_rows.extend(summaries)
        schedule_rows.extend(schedules)
        history_rows.extend(histories)

        save_results(
            summary_rows,
            schedule_rows,
            history_rows
        )

        completed.add(instance_id)

        print("\nResults saved.", flush=True)

    total_runtime = time.perf_counter() - start_time

    print("\n" + "=" * 75)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 75)

    print("Instances:", len(completed))
    print("Method runs:", len(summary_rows))
    print("Schedule records:", len(schedule_rows))
    print("LR history records:", len(history_rows))

    print(
        f"Current session runtime: "
        f"{total_runtime:.2f} seconds"
    )

    print("\nOutput directory:", RESULT_DIR)


if __name__ == "__main__":

    main()
