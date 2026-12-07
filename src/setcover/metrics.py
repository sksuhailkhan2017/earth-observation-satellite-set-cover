import numpy as np
from setcover.instance import SetCoverInstance

def total_cost(inst: SetCoverInstance, selected: np.ndarray) -> float:
    """calculate the total cost of the selected candidates"""
    return float(np.sum(inst.costs[selected])) # add the costs of all selected candidates

def is_feasible(inst: SetCoverInstance, selected: np.ndarray) -> bool:
    """check if every target is covered"""
    coverage = np.asarray(inst.A[selected].sum(axis=0)).ravel() # count how many times each target is covered
    return bool(np.all(coverage > 0)) # every target must be covered at least once

def harmonic(d: int) -> float:
    """calculate the harmonic approximation bound"""
    if d < 0:
        raise ValueError("d must be nonnegative")
    return sum(1/i for i in range(1, d+1)) # calculate 1 + 1/2 + 1/3 up to 1/d

def gap(cost: float, bound: float) -> float:
    """calculate the relative gap between the cost and the bound"""
    if not np.isfinite(cost) or not np.isfinite(bound) or bound <= 0:
        return float("nan") # the relative gap is undefined without a valid positive bound
    return (cost-bound)/bound # return the relative gap as a decimal
