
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
# 1. Pairwise sequencing formulation
# ============================================================

def solve_ps(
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

    J = range(n)
    K = range(m)

    pairs = [
        (i, j)
        for i in J
        for j in J
        if i < j
    ]

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    method = "PS-LP" if relax else "PS-MIP"

    model = gp.Model(method)

    model.Params.OutputFlag = int(verbose)
    model.Params.TimeLimit = time_limit
    model.Params.Threads = 1
    model.Params.Seed = 42

    if not relax:
        model.Params.MIPGap = 1e-4

    vtype = GRB.CONTINUOUS if relax else GRB.BINARY

    # --------------------------------------------------------
    # Decision variables
    # --------------------------------------------------------

    # Start time of job i
    S = model.addVars(
        J,
        lb={i: float(r[i]) for i in J},
        ub={i: float(H - p[i]) for i in J},
        vtype=GRB.CONTINUOUS,
        name="S"
    )

    # Whether job i is assigned to crew k
    y = model.addVars(
        J,
        K,
        lb=0,
        ub=1,
        vtype=vtype,
        name="y"
    )

    # Whether job i precedes job j
    z = model.addVars(
        pairs,
        lb=0,
        ub=1,
        vtype=vtype,
        name="z"
    )

    # --------------------------------------------------------
    # Objective function
    # --------------------------------------------------------

    model.setObjective(
        gp.quicksum(
            w[i] * (S[i] + p[i])
            for i in J
        ),
        GRB.MINIMIZE
    )

    # --------------------------------------------------------
    # Constraint 1: Each job is assigned to exactly one crew
    # --------------------------------------------------------

    model.addConstrs(
        (
            gp.quicksum(y[i, k] for k in K) == 1
            for i in J
        ),
        name="assignment"
    )

    # --------------------------------------------------------
    # Constraint 2: Pairwise non-overlap constraints
    # --------------------------------------------------------

    for i, j in pairs:

        M_ij = H - r[j]
        M_ji = H - r[i]

        for k in K:

            # If both jobs use crew k and z[i,j] = 1,
            # job i must finish before job j starts.

            model.addConstr(
                S[i] + p[i]
                <= S[j] + M_ij * (
                    3 - y[i, k] - y[j, k] - z[i, j]
                ),
                name=f"order1_{i}_{j}_{k}"
            )

            # If both jobs use crew k and z[i,j] = 0,
            # job j must finish before job i starts.

            model.addConstr(
                S[j] + p[j]
                <= S[i] + M_ji * (
                    2 - y[i, k] - y[j, k] + z[i, j]
                ),
                name=f"order2_{i}_{j}_{k}"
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
        "crew_assignment": None,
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

            start_times = np.array([
                S[i].X for i in J
            ])

            crew_assignment = np.array([
                max(K, key=lambda k: y[i, k].X)
                for i in J
            ], dtype=int)

            completion_times = start_times + p

            # Check overall schedule feasibility
            feasible = check_feasibility(
                instance, start_times
            )

            assert feasible, "PS-MIP schedule is infeasible."

            # Check explicit crew assignments
            for i in J:

                assigned = sum(
                    y[i, k].X > 0.5 for k in K
                )

                assert assigned == 1

            # Check non-overlap on each crew
            for k in K:

                jobs = [
                    i for i in J
                    if crew_assignment[i] == k
                ]

                jobs.sort(
                    key=lambda i: start_times[i]
                )

                for i, j in zip(jobs[:-1], jobs[1:]):

                    assert (
                        completion_times[i]
                        <= start_times[j] + 1e-5
                    ), "Overlapping jobs on the same crew."

            objective = compute_objective(
                instance, start_times
            )

            assert np.isclose(
                objective,
                model.ObjVal,
                rtol=1e-8,
                atol=1e-5
            )

            result["S"] = start_times
            result["C"] = completion_times
            result["crew_assignment"] = crew_assignment
            result["objective"] = objective
            result["gap"] = model.MIPGap
            result["feasible"] = feasible
            result["makespan"] = float(
                np.max(completion_times)
            )

    model.dispose()

    return result


# ============================================================
# 2. Individual solver functions
# ============================================================

def solve_ps_mip(instance, time_limit=300, verbose=False):

    return solve_ps(
        instance,
        relax=False,
        time_limit=time_limit,
        verbose=verbose
    )


def solve_ps_lp(instance, time_limit=300, verbose=False):

    return solve_ps(
        instance,
        relax=True,
        time_limit=time_limit,
        verbose=verbose
    )


# ============================================================
# 3. Test and compare formulations
# ============================================================

if __name__ == "__main__":

    from time_indexed import (
        solve_ti_lp,
        solve_ti_mip
    )

    instance = load_instance(
        "instances/scale_n10_s101.csv"
    )

    print("Number of jobs:", instance["n"])
    print("Number of crews:", instance["m"])
    print("Planning horizon:", instance["H"])

    # Solve both formulations
    ti_lp = solve_ti_lp(instance)
    ti_mip = solve_ti_mip(instance)

    ps_lp = solve_ps_lp(instance)
    ps_mip = solve_ps_mip(instance, verbose=True)

    results = [ti_lp, ti_mip, ps_lp, ps_mip]

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    for result in results:

        print("\n" + "=" * 50)
        print("Method:", result["method"])
        print("Status:", result["status"])
        print("Objective:", result["objective"])
        print("Lower bound:", result["lower_bound"])
        print("Number of variables:", result["num_vars"])
        print("Number of constraints:",
              result["num_constraints"])
        print("Nodes:", result["nodes"])
        print(f"Build time: {result['build_time']:.6f} seconds")
        print(f"Solver runtime: {result['solver_runtime']:.6f} seconds")
        print(f"Total runtime: {result['runtime']:.6f} seconds")

        if result["S"] is not None:

            print("MIP gap:", result["gap"])
            print("Feasible:", result["feasible"])
            print("Makespan:", result["makespan"])

            print("\nStart times:")
            print(np.round(result["S"], 6))

            print("\nCompletion times:")
            print(np.round(result["C"], 6))

            if result["method"] == "PS-MIP":

                print("\nCrew assignments:")
                print(result["crew_assignment"] + 1)

    # --------------------------------------------------------
    # Formulation comparison
    # --------------------------------------------------------

    print("\n" + "=" * 50)
    print("FORMULATION COMPARISON")

    if all(
        result["status"] == "OPTIMAL"
        for result in results
    ):

        z_ti = ti_mip["objective"]
        z_ps = ps_mip["objective"]

        lb_ti = ti_lp["objective"]
        lb_ps = ps_lp["objective"]

        ti_gap = (z_ti - lb_ti) / z_ti * 100
        ps_gap = (z_ps - lb_ps) / z_ps * 100

        print("TI-MIP objective:", z_ti)
        print("PS-MIP objective:", z_ps)

        print("\nTI-LP lower bound:", lb_ti)
        print("PS-LP lower bound:", lb_ps)

        print(f"\nTI relaxation gap: {ti_gap:.4f}%")
        print(f"PS relaxation gap: {ps_gap:.4f}%")

        # Compare MIP objectives using certified bounds
        tol = 1e-5

        assert ti_mip["lower_bound"] <= z_ps + tol
        assert ps_mip["lower_bound"] <= z_ti + tol

        assert lb_ti <= z_ti + tol
        assert lb_ps <= z_ps + tol

        if np.isclose(
            z_ti, z_ps, rtol=0, atol=1e-5
        ):
            print("\nBoth MIP objectives match.")
        else:
            print("\nMIP objectives differ; inspect solver gaps.")

        print("All bound validation checks passed.")

    else:

        print("\nNot all models reached optimal status.")
        print("Compare the available bounds and incumbents.")
