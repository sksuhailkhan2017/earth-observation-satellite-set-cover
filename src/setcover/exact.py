"""Exact and brute-force solvers for the Set Cover problem."""

from __future__ import annotations
import itertools
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from setcover.instance import SetCoverInstance


def solve_exact(inst: SetCoverInstance, time_limit: float = 60.0) -> tuple[np.ndarray, str, float]:
    """Solve a Set Cover instance exactly using Mixed-Integer Linear Programming (HiGHS).
    """
    n = inst.n
    c = np.asarray(inst.costs, dtype=float)
    constraints = LinearConstraint(inst.A.T, lb=1.0, ub=np.inf)
    integrality = np.ones(n, dtype=int)
    bounds = Bounds(lb=0.0, ub=1.0)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": time_limit},
    )

    lower_bound = float(res.mip_dual_bound) if getattr(res, "mip_dual_bound", None) is not None else float("nan")

    if res.x is None:
        status = "no_solution" if res.status == 1 else "error"
        return np.array([], dtype=int), status, lower_bound

    if res.status == 0:
        status = "optimal"
    elif res.status == 1:
        status = "time_limit"
    else:
        status = "error"

    selected = np.flatnonzero(res.x > 0.5)
    return selected, status, lower_bound


def brute_force(inst: SetCoverInstance) -> np.ndarray:
    """Find the true minimum-cost Set Cover by exhaustive search over all 2^n subsets.
    """
    if inst.n > 15:
        raise ValueError(f"brute_force supports n <= 15, got n={inst.n}")

    best_cost = np.inf
    best_subset: tuple[int, ...] | None = None

    for k in range(1, inst.n + 1):
        for subset in itertools.combinations(range(inst.n), k):
            idx = list(subset)
            # Feasible iff every target column has at least one covering candidate
            if np.all(inst.A[idx].sum(axis=0) > 0):
                cost = float(np.sum(inst.costs[idx]))
                if cost < best_cost:
                    best_cost = cost
                    best_subset = subset

    if best_subset is None:
        raise ValueError("Instance is infeasible: no subset covers all targets.")

    return np.array(best_subset, dtype=int)