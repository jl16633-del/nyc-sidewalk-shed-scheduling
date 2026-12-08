
import numpy as np
import time

from utils import (
    load_instance,
    compute_objective,
    check_feasibility
)

from heuristic import list_scheduling


# ============================================================
# 1. Solve independent Lagrangian subproblems
# ============================================================

def solve_subproblems(instance, lam):

    n = instance["n"]
    m = instance["m"]
    H = instance["H"]

    w = instance["w"]
    p = instance["p"]
    r = instance["r"]

    # Prefix sums of Lagrangian multipliers
    prefix = np.concatenate(
        ([0.0], np.cumsum(lam))
    )

    S_hat = np.zeros(n, dtype=int)

    # Constant term in the Lagrangian
    dual_value = -m * np.sum(lam)

    for i in range(n):

        # Feasible start times for job i
        T_i = np.arange(
            r[i], H - p[i] + 1
        )

        # Total capacity penalty during processing
        penalty = (
            prefix[T_i + p[i]]
            - prefix[T_i]
        )

        # Modified objective coefficients
        costs = (
            w[i] * (T_i + p[i])
            + penalty
        )

        # Choose the minimum-cost start time
        best = np.argmin(costs)

        S_hat[i] = T_i[best]

        dual_value += costs[best]

    return S_hat, float(dual_value)


# ============================================================
# 2. Compute capacity residual / subgradient
# ============================================================

def compute_subgradient(instance, S_hat):

    n = instance["n"]
    m = instance["m"]
    H = instance["H"]
    p = instance["p"]

    usage = np.zeros(H, dtype=int)

    for i in range(n):

        usage[
            S_hat[i]:S_hat[i] + p[i]
        ] += 1

    g = usage - m

    return g


# ============================================================
# 3. Recover a feasible schedule
# ============================================================

def recover_schedule(instance, S_hat):

    n = instance["n"]
    m = instance["m"]

    w = instance["w"]
    p = instance["p"]
    r = instance["r"]

    wspt = w / p

    S = np.full(n, -1, dtype=int)

    crew_assignment = np.full(
        n, -1, dtype=int
    )

    crew_available = np.zeros(
        m, dtype=int
    )

    unscheduled = set(range(n))

    while unscheduled:

        # Earliest available crew
        k = np.argmin(crew_available)

        t = crew_available[k]

        # Released and unscheduled jobs
        available = [
            i for i in unscheduled
            if r[i] <= t
        ]

        if not available:

            t = min(
                r[i] for i in unscheduled
            )

            available = [
                i for i in unscheduled
                if r[i] <= t
            ]

        # Priority:
        # 1. Earlier relaxed start time
        # 2. Higher WSPT score
        # 3. Smaller job index

        i = min(
            available,
            key=lambda j: (
                S_hat[j],
                -wspt[j],
                j
            )
        )

        S[i] = t

        crew_assignment[i] = k

        crew_available[k] = t + p[i]

        unscheduled.remove(i)

    feasible = check_feasibility(
        instance, S
    )

    assert feasible, \
        "LR recovery produced an infeasible schedule."

    objective = compute_objective(
        instance, S
    )

    return S, crew_assignment, objective


# ============================================================
# 4. Lagrangian relaxation algorithm
# ============================================================

def solve_lr(
    instance,
    max_iterations=2000,
    time_limit=300,
    gap_tolerance=1e-4,
    theta_initial=1.5,
    theta_min=1e-4,
    stagnation_limit=100,
    verbose=False
):

    start_time = time.perf_counter()

    H = instance["H"]
    p = instance["p"]

    # --------------------------------------------------------
    # Initialization
    # --------------------------------------------------------

    lam = np.zeros(H, dtype=float)

    theta = theta_initial

    LB = -np.inf

    best_lambda = lam.copy()

    # Initial upper bound:
    # best of AGE, LEN and WSPT

    initial_solutions = [
        list_scheduling(instance, rule)
        for rule in ["AGE", "LEN", "WSPT"]
    ]

    best_initial = min(
        initial_solutions,
        key=lambda result: result["objective"]
    )

    UB = best_initial["objective"]

    initial_UB = UB

    best_S = best_initial["S"].copy()

    best_crew = best_initial[
        "crew_assignment"
    ].copy()

    history = []

    no_improvement = 0

    status = "ITERATION_LIMIT"

    # --------------------------------------------------------
    # Subgradient iterations
    # --------------------------------------------------------

    for k in range(1, max_iterations + 1):

        elapsed = (
            time.perf_counter() - start_time
        )

        if elapsed >= time_limit:
            status = "TIME_LIMIT"
            break

        # Step 1: Solve relaxed subproblems

        S_hat, dual_value = solve_subproblems(
            instance, lam
        )

        # Step 2: Update best lower bound

        if dual_value > LB + 1e-8:

            LB = dual_value

            best_lambda = lam.copy()

            no_improvement = 0

        else:

            no_improvement += 1

        # Step 3: Compute subgradient

        g = compute_subgradient(
            instance, S_hat
        )

        norm_squared = float(
            np.dot(g, g)
        )

        # Step 4: Recover a feasible solution

        S_rec, crew_rec, Z_rec = recover_schedule(
            instance, S_hat
        )

        if Z_rec < UB:

            UB = Z_rec

            best_S = S_rec.copy()

            best_crew = crew_rec.copy()

        # Also consider the relaxed schedule itself
        # whenever it satisfies the capacity constraints.

        if np.all(g <= 0):

            assert check_feasibility(
                instance, S_hat
            )

            Z_hat = compute_objective(
                instance, S_hat
            )

            if Z_hat < UB:

                UB = Z_hat

                best_S = S_hat.copy()

                # Reconstruct explicit crew assignments
                crew_available = np.zeros(
                    instance["m"], dtype=int
                )

                best_crew = np.full(
                    instance["n"], -1, dtype=int
                )

                for i in sorted(
                    range(instance["n"]),
                    key=lambda j: (best_S[j], j)
                ):

                    c = np.argmin(crew_available)

                    assert (
                        crew_available[c] <= best_S[i]
                    )

                    best_crew[i] = c

                    crew_available[c] = (
                        best_S[i] + p[i]
                    )

        # Step 5: Compute relative gap

        assert LB <= UB + 1e-5, \
            "Lagrangian lower bound exceeds upper bound."

        gap = max(
            0.0, (UB - LB) / UB
        )

        # Record convergence history

        history.append({
            "iteration": k,
            "dual_value": dual_value,
            "lower_bound": LB,
            "upper_bound": UB,
            "recovered_objective": Z_rec,
            "gap": gap,
            "theta": theta,
            "subgradient_norm": np.sqrt(
                norm_squared
            ),
            "max_capacity_violation": int(
                max(0, np.max(g))
            ),
            "runtime": (
                time.perf_counter() - start_time
            )
        })

        if verbose and (
            k == 1
            or k % 100 == 0
            or gap <= gap_tolerance
        ):

            print(
                f"Iter {k:4d} | "
                f"LB = {LB:12.2f} | "
                f"UB = {UB:12.2f} | "
                f"Gap = {100 * gap:8.4f}% | "
                f"Theta = {theta:.6f}"
            )

        # Step 6: Stopping criteria

        if gap <= gap_tolerance:

            status = "GAP_TOLERANCE"
            break

        if norm_squared == 0:

            status = "ZERO_SUBGRADIENT"
            break

        # Step 7: Reduce step-size parameter
        # if the best lower bound stagnates

        if no_improvement >= stagnation_limit:

            theta = max(
                theta / 2,
                theta_min
            )

            no_improvement = 0

        # Step 8: Compute step size

        alpha = (
            theta
            * max(0.0, UB - dual_value)
            / norm_squared
        )

        # Step 9: Projected subgradient update

        lam = np.maximum(
            0.0,
            lam + alpha * g
        )

    # --------------------------------------------------------
    # Final results
    # --------------------------------------------------------

    runtime = (
        time.perf_counter() - start_time
    )

    feasible = check_feasibility(
        instance, best_S
    )

    assert feasible

    assert np.isclose(
        compute_objective(instance, best_S),
        UB
    )

    final_gap = max(
        0.0, (UB - LB) / UB
    )

    return {
        "method": "LR",
        "status": status,
        "objective": UB,
        "lower_bound": LB,
        "upper_bound": UB,
        "initial_upper_bound": initial_UB,
        "initial_method": best_initial["method"],
        "gap": final_gap,
        "runtime": runtime,
        "iterations": len(history),
        "S": best_S,
        "C": best_S + p,
        "crew_assignment": best_crew,
        "feasible": feasible,
        "makespan": int(np.max(best_S + p)),
        "multipliers": best_lambda,
        "history": history
    }


# ============================================================
# 5. Test on a small instance
# ============================================================

if __name__ == "__main__":

    import pandas as pd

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

    # Solve LR

    print("\nLAGRANGIAN RELAXATION")
    print("=" * 70)

    lr = solve_lr(
        instance,
        max_iterations=2000,
        time_limit=300,
        verbose=True
    )

    # Reference solutions

    ti_lp = solve_ti_lp(instance)

    ti_mip = solve_ti_mip(instance)

    # Print LR results

    print("\n" + "=" * 70)
    print("FINAL LR RESULTS")

    print("Status:", lr["status"])
    print("Initial method:", lr["initial_method"])

    print(
        "Initial upper bound:",
        lr["initial_upper_bound"]
    )

    print("Final upper bound:", lr["upper_bound"])
    print("Final lower bound:", lr["lower_bound"])
    print(f"LR gap: {lr['gap'] * 100:.6f}%")
    print("Iterations:", lr["iterations"])
    print(f"Runtime: {lr['runtime']:.6f} seconds")
    print("Feasible:", lr["feasible"])
    print("Makespan:", lr["makespan"])

    print("\nStart times:")
    print(lr["S"])

    print("\nCompletion times:")
    print(lr["C"])

    print("\nCrew assignments:")
    print(lr["crew_assignment"] + 1)

    # --------------------------------------------------------
    # Compare against TI-LP and TI-MIP
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("BOUND COMPARISON")

    print("LR lower bound:", lr["lower_bound"])
    print("TI-LP lower bound:", ti_lp["objective"])
    print("TI-MIP objective:", ti_mip["objective"])
    print("LR upper bound:", lr["upper_bound"])

    tol = 1e-5

    if ti_lp["status"] == "OPTIMAL":

        z_lp = ti_lp["objective"]

        assert lr["lower_bound"] <= z_lp + tol

        dual_gap = (
            (z_lp - lr["lower_bound"])
            / z_lp
            * 100
        )

        print(
            f"\nLR dual-bound gap: {dual_gap:.6f}%"
        )

    if (
        ti_mip["status"] == "OPTIMAL"
        and ti_mip["gap"] <= 1e-10
    ):

        z_opt = ti_mip["objective"]

        assert lr["lower_bound"] <= z_opt + tol

        assert z_opt <= lr["upper_bound"] + tol

        primal_gap = (
            (lr["upper_bound"] - z_opt)
            / z_opt
            * 100
        )

        print(
            f"LR primal optimality gap: "
            f"{primal_gap:.6f}%"
        )

    print("\nAll LR validation checks passed.")

    # --------------------------------------------------------
    # Save convergence history
    # --------------------------------------------------------

    history = pd.DataFrame(lr["history"])

    history.to_csv(
        "lr_test_history.csv",
        index=False
    )

    print(
        "\nConvergence history saved to "
        "lr_test_history.csv"
    )
