
import numpy as np
import gurobipy as gp
from gurobipy import GRB
import time

from utils import (
    load_instance,
    compute_objective,
    check_feasibility
)


# ============================================================
# 1. Time-indexed formulation
# ============================================================

def solve_ti(
    instance,
    relax=False,
    time_limit=300,
    verbose=False
):

    start_time = time.perf_counter()

    n = instance["n"]
    m = instance["m"]
    H = instance["H"]

    w = instance["w"]
    p = instance["p"]
    r = instance["r"]

    # --------------------------------------------------------
    # Feasible start times
    # --------------------------------------------------------

    T = {
        i: range(r[i], H - p[i] + 1)
        for i in range(n)
    }

    indices = [
        (i, t)
        for i in range(n)
        for t in T[i]
    ]

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    method = "TI-LP" if relax else "TI-MIP"

    model = gp.Model(method)

    model.Params.OutputFlag = int(verbose)
    model.Params.TimeLimit = time_limit
    model.Params.Threads = 1
    model.Params.Seed = 42

    if not relax:
        model.Params.MIPGap = 1e-4

    # --------------------------------------------------------
    # Decision variables
    # --------------------------------------------------------

    vtype = GRB.CONTINUOUS if relax else GRB.BINARY

    x = model.addVars(
        indices,
        lb=0,
        ub=1,
        vtype=vtype,
        name="x"
    )

    # --------------------------------------------------------
    # Objective function
    # --------------------------------------------------------

    model.setObjective(
        gp.quicksum(
            w[i] * (t + p[i]) * x[i, t]
            for i, t in indices
        ),
        GRB.MINIMIZE
    )

    # --------------------------------------------------------
    # Constraint 1: Each job starts exactly once
    # --------------------------------------------------------

    model.addConstrs(
        (
            gp.quicksum(x[i, t] for t in T[i]) == 1
            for i in range(n)
        ),
        name="assignment"
    )

    # --------------------------------------------------------
    # Constraint 2: Crew capacity
    # --------------------------------------------------------

    active = [[] for _ in range(H)]

    for i, t in indices:

        for s in range(t, t + p[i]):

            active[s].append(x[i, t])

    model.addConstrs(
        (
            gp.quicksum(active[s]) <= m
            for s in range(H)
        ),
        name="capacity"
    )

    # --------------------------------------------------------
    # Solve
    # --------------------------------------------------------

    model.update()

    num_vars = model.NumVars
    num_constraints = model.NumConstrs

    build_time = time.perf_counter() - start_time

    model.optimize()

    runtime = time.perf_counter() - start_time

    # --------------------------------------------------------
    # Collect results
    # --------------------------------------------------------

    status_names = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.INTERRUPTED: "INTERRUPTED",
        GRB.SUBOPTIMAL: "SUBOPTIMAL"
    }

    result = {
        "method": method,
        "status": status_names.get(
            model.Status, str(model.Status)
        ),
        "objective": None,
        "lower_bound": None,
        "gap": None,
        "runtime": runtime,
        "solver_runtime": model.Runtime,
        "build_time": build_time,
        "num_vars": num_vars,
        "num_constraints": num_constraints,
        "nodes": None,
        "S": None,
        "C": None,
        "feasible": None,
        "makespan": None
    }

    # --------------------------------------------------------
    # LP relaxation results
    # --------------------------------------------------------

    if relax:

        if model.SolCount > 0:
            result["objective"] = model.ObjVal

        if model.Status == GRB.OPTIMAL:
            result["lower_bound"] = model.ObjVal

    # --------------------------------------------------------
    # MIP results
    # --------------------------------------------------------

    else:

        result["nodes"] = model.NodeCount

        if model.Status in (
            GRB.OPTIMAL,
            GRB.TIME_LIMIT,
            GRB.INTERRUPTED,
            GRB.SUBOPTIMAL
        ):
            result["lower_bound"] = model.ObjBound

        if model.SolCount > 0:

            S = np.full(n, -1, dtype=int)

            for i, t in indices:

                if x[i, t].X > 0.5:
                    S[i] = t

            feasible = check_feasibility(instance, S)

            assert feasible, "TI-MIP produced an infeasible schedule."

            objective = compute_objective(instance, S)

            assert np.isclose(
                objective,
                model.ObjVal,
                rtol=1e-8,
                atol=1e-5
            )

            result["S"] = S
            result["C"] = S + p
            result["objective"] = objective
            result["gap"] = model.MIPGap
            result["feasible"] = feasible
            result["makespan"] = int(np.max(S + p))

    model.dispose()

    return result


# ============================================================
# 2. Individual solver functions
# ============================================================

def solve_ti_mip(instance, time_limit=300, verbose=False):

    return solve_ti(
        instance,
        relax=False,
        time_limit=time_limit,
        verbose=verbose
    )


def solve_ti_lp(instance, time_limit=300, verbose=False):

    return solve_ti(
        instance,
        relax=True,
        time_limit=time_limit,
        verbose=verbose
    )


# ============================================================
# 3. Test on a small instance
# ============================================================

if __name__ == "__main__":

    from heuristic import solve_wspt

    instance = load_instance(
        "instances/scale_n10_s101.csv"
    )

    print("Number of jobs:", instance["n"])
    print("Number of crews:", instance["m"])
    print("Planning horizon:", instance["H"])

    # Solve LP relaxation
    lp = solve_ti_lp(instance)

    # Solve integer formulation
    mip = solve_ti_mip(instance, verbose=True)

    # WSPT baseline
    wspt = solve_wspt(instance)

    # Print results
    for result in [lp, mip]:

        print("\n" + "=" * 50)
        print("Method:", result["method"])
        print("Status:", result["status"])
        print("Objective:", result["objective"])
        print("Lower bound:", result["lower_bound"])
        print("Number of variables:", result["num_vars"])
        print("Number of constraints:", result["num_constraints"])
        print("Nodes:", result["nodes"])
        print(f"Build time: {result['build_time']:.6f} seconds")
        print(f"Solver runtime: {result['solver_runtime']:.6f} seconds")
        print(f"Total runtime: {result['runtime']:.6f} seconds")

        if result["S"] is not None:

            print("MIP gap:", result["gap"])
            print("Feasible:", result["feasible"])
            print("Makespan:", result["makespan"])

            print("\nStart times:")
            print(result["S"])

            print("\nCompletion times:")
            print(result["C"])

    # --------------------------------------------------------
    # Compare LP, MIP and heuristic
    # --------------------------------------------------------

    print("\n" + "=" * 50)
    print("METHOD COMPARISON")

    print("TI-LP objective:", lp["objective"])
    print("TI-MIP objective:", mip["objective"])
    print("WSPT objective:", wspt["objective"])

    if (
        lp["status"] == "OPTIMAL"
        and mip["status"] == "OPTIMAL"
    ):

        z_lp = lp["objective"]
        z_mip = mip["objective"]
        z_wspt = wspt["objective"]

        lp_gap = (z_mip - z_lp) / z_mip * 100

        wspt_gap = (z_wspt - z_mip) / z_mip * 100

        print(f"\nLP relaxation gap: {lp_gap:.4f}%")
        print(f"WSPT optimality gap: {wspt_gap:.4f}%")

        tol = 1e-5

        assert z_lp <= z_mip + tol
        assert z_mip <= z_wspt + tol

        print("\nAll validation checks passed.")

    else:

        print("\nOptimality not established for both models.")
