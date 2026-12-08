import numpy as np
import time

from utils import (
    load_instance,
    compute_objective,
    check_feasibility
)


# ============================================================
# 1. Priority scores
# ============================================================

def get_priority(instance, rule):

    if rule == "AGE":
        return instance["a"]

    elif rule == "LEN":
        return instance["w"]

    elif rule == "WSPT":
        return instance["w"] / instance["p"]

    else:
        raise ValueError(f"Unknown priority rule: {rule}")


# ============================================================
# 2. List scheduling algorithm
# ============================================================

def list_scheduling(instance, rule):

    start_time = time.perf_counter()

    n = instance["n"]
    m = instance["m"]
    p = instance["p"]
    r = instance["r"]

    priority = get_priority(instance, rule)

    # Initialize schedule
    S = np.full(n, -1, dtype=int)
    crew_assignment = np.full(n, -1, dtype=int)

    # Earliest available time of each crew
    crew_available = np.zeros(m, dtype=int)

    # Set of unscheduled jobs
    unscheduled = set(range(n))

    while unscheduled:

        # Find the earliest available crew
        k = np.argmin(crew_available)
        t = crew_available[k]

        # Find released and unscheduled jobs
        available = [
            i for i in unscheduled
            if r[i] <= t
        ]

        # If no job is available, wait until the next release
        if not available:

            t = min(r[i] for i in unscheduled)

            available = [
                i for i in unscheduled
                if r[i] <= t
            ]

        # Select the job with the highest priority
        # Break ties using the smallest job index
        i = min(
            available,
            key=lambda j: (-priority[j], j)
        )

        # Schedule the selected job
        S[i] = t
        crew_assignment[i] = k

        # Update crew availability
        crew_available[k] = t + p[i]

        # Remove the scheduled job
        unscheduled.remove(i)

    runtime = time.perf_counter() - start_time

    # Evaluate the resulting schedule
    objective = compute_objective(instance, S)
    feasible = check_feasibility(instance, S)

    assert feasible, f"{rule} produced an infeasible schedule."

    return {
        "method": rule,
        "S": S,
        "C": S + p,
        "crew_assignment": crew_assignment,
        "objective": objective,
        "runtime": runtime,
        "feasible": feasible,
        "makespan": int(np.max(S + p))
    }


# ============================================================
# 3. Run individual priority rules
# ============================================================

def solve_age(instance):
    return list_scheduling(instance, "AGE")


def solve_len(instance):
    return list_scheduling(instance, "LEN")


def solve_wspt(instance):
    return list_scheduling(instance, "WSPT")


# ============================================================
# 4. Test on a small instance
# ============================================================

if __name__ == "__main__":

    instance = load_instance(
        "instances/scale_n10_s101.csv"
    )

    print("Number of jobs:", instance["n"])
    print("Number of crews:", instance["m"])
    print("Planning horizon:", instance["H"])

    for rule in ["AGE", "LEN", "WSPT"]:

        result = list_scheduling(instance, rule)

        print("\n" + "=" * 50)
        print("Method:", result["method"])
        print("Objective:", result["objective"])
        print("Makespan:", result["makespan"])
        print(f"Runtime: {result['runtime']:.6f} seconds")
        print("Feasible:", result["feasible"])

        print("\nStart times:")
        print(result["S"])

        print("\nCompletion times:")
        print(result["C"])

        print("\nCrew assignments:")
        print(result["crew_assignment"] + 1)