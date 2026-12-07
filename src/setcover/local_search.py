import numpy as np
from setcover.instance import SetCoverInstance

def remove_redundant(inst: SetCoverInstance, selected: np.ndarray) -> np.ndarray:
    """Remove unnecessary candidates from a valid cover in descending order of cost."""
    sel = np.unique(selected)
    count = np.zeros(inst.m, dtype =np.int64)
    for j in sel: 
        count[inst.targets_of(j)] += 1
    
    if np.any(count==0):
        raise ValueError("selected candidates do not cover every target")

    order = np.argsort(-inst.costs[sel], kind="stable")
    keep = np.ones(len(sel),dtype=bool)

    for p in order:
        j= sel[p]
        T=inst.targets_of(j)
        if np.all(count[T] >= 2):
            keep[p] = False
            count[T] -= 1

    return sel[keep]