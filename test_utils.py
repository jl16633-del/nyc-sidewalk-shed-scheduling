import numpy as np
from utils import (
    load_instance,
    compute_objective,
    check_feasibility
)


# Load a real instance
instance = load_instance(
    "instances/scale_n10_s101.csv"
)

print("Number of jobs:", instance["n"])
print("Number of crews:", instance["m"])
print("Planning horizon:", instance["H"])

print("\nWeights:", instance["w"])
print("Processing times:", instance["p"])
print("Release dates:", instance["r"])


# Test a simple example
test_instance = {
    "n": 3,
    "m": 2,
    "H": 10,
    "w": np.array([100, 200, 300]),
    "p": np.array([4, 6, 6]),
    "r": np.array([0, 2, 0])
}

S_feasible = np.array([0, 2, 4])
S_infeasible = np.array([0, 2, 2])

print("\nFeasible schedule:")
print("Objective:", compute_objective(
    test_instance, S_feasible
))
print("Feasible:", check_feasibility(
    test_instance, S_feasible
))

print("\nInfeasible schedule:")
print("Feasible:", check_feasibility(
    test_instance, S_infeasible
))

assert compute_objective(
    test_instance, S_feasible
) == 5000

assert check_feasibility(
    test_instance, S_feasible
)

assert not check_feasibility(
    test_instance, S_infeasible
)

print("\nAll tests passed.")