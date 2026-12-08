import numpy as np
import pandas as pd


# ============================================================
# 1. Load instance
# ============================================================

def load_instance(file_path):
    df = pd.read_csv(file_path, dtype={"BIN": str})
    df = df.sort_values("job_id").reset_index(drop=True)

    instance = {
        "n": len(df),
        "m": int(df["m"].iloc[0]),
        "H": int(df["H"].iloc[0]),
        "w": df["w"].to_numpy(dtype=float),
        "a": df["a"].to_numpy(dtype=int),
        "p": df["p"].to_numpy(dtype=int),
        "r": df["r"].to_numpy(dtype=int),
        "d": df["d"].to_numpy(dtype=int),
        "BIN": df["BIN"].to_numpy()
    }

    # Validate input data
    assert instance["n"] > 0
    assert instance["m"] > 0
    assert df["BIN"].is_unique
    assert df["job_id"].is_unique
    assert df["m"].nunique() == 1
    assert df["H"].nunique() == 1
    assert np.all(instance["w"] > 0)
    assert np.all(instance["p"] > 0)
    assert np.all(instance["r"] >= 0)
    assert np.all(instance["d"] >= 0)
    assert np.all(
        instance["r"] + instance["p"] <= instance["H"]
    )

    return instance


# ============================================================
# 2. Compute objective value
# ============================================================

def compute_objective(instance, S):
    S = np.asarray(S, dtype=float)

    w = instance["w"]
    p = instance["p"]

    if S.shape != (instance["n"],):
        raise ValueError("Invalid start-time array.")

    C = S + p
    Z = np.dot(w, C)

    return float(Z)


# ============================================================
# 3. Check schedule feasibility
# ============================================================

def check_feasibility(instance, S, tol=1e-6):
    S = np.asarray(S, dtype=float)

    n = instance["n"]
    m = instance["m"]
    H = instance["H"]
    p = instance["p"]
    r = instance["r"]

    # Check that every job is scheduled
    if S.shape != (n,):
        return False

    if not np.all(np.isfinite(S)):
        return False

    # Check release dates
    if np.any(S < r - tol):
        return False

    # Check planning horizon
    C = S + p

    if np.any(C > H + tol):
        return False

    # Check crew capacity at every job start time
    for t in S:
        active_jobs = np.sum(
            (S <= t + tol) & (C > t + tol)
        )

        if active_jobs > m:
            return False

    return True