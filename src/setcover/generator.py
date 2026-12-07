import numpy as np
from scipy.spatial import cKDTree
from setcover.instance import SetCoverInstance

def generate(n: int, m: int, density: float, clustered: bool, cost_scheme: str, seed: int) -> SetCoverInstance:
    """generate a synthetic satellite coverage instance"""

    if n <= 0 or m <= 0:
        raise ValueError("n and m must be positive")
    if not 0 < density <= 1:
        raise ValueError("density must be between 0 and 1")
    if cost_scheme not in ("uniform", "area", "area_noise"):
        raise ValueError("Unknown cost scheme")
    rng = np.random.default_rng(seed) # create a reproducible random number generator

    if clustered:
        cluster_centers = rng.uniform(0, 1, size=(5, 2)) # generate five cluster centers
        cluster_indices = rng.integers(0, 5, size=m) # assign each target to a cluster
        targets = cluster_centers[cluster_indices]+rng.normal(0, 0.05, size=(m, 2)) # generate targets around their cluster centers
        targets = np.clip(targets, 0, 1) # keep all targets inside the unit square
    else:
        targets = rng.uniform(0, 1, size=(m, 2)) # distribute targets uniformly across the unit square

    centers = rng.uniform(0, 1, size=(n, 2)) # generate satellite footprint centers
    base_radius = np.sqrt(density/np.pi) # calculate the radius from the requested coverage density
    radii = base_radius*rng.uniform(0.8, 1.2, size=n) # introduce variation in footprint sizes
    target_tree = cKDTree(targets) # build a spatial tree for efficient target searches
    sets = target_tree.query_ball_point(centers, radii) # find targets inside each satellite footprint
    sets = [list(s) for s in sets]
    covered = np.zeros(m, dtype=bool) # track which targets are covered by at least one candidate

    for candidate_targets in sets:
        covered[candidate_targets] = True

    uncovered = np.flatnonzero(~covered) # retrieve the indices of uncovered targets
    if len(uncovered) > 0:
        center_tree = cKDTree(centers)
        _, nearest_centers = center_tree.query(targets[uncovered]) # find the nearest candidate for each uncovered target
        for target_index, candidate_index in zip(uncovered, nearest_centers):
            sets[candidate_index].append(int(target_index)) # repair uncovered targets to guarantee feasibility

    areas = np.pi*radii**2 # calculate the original footprint areas
    if cost_scheme == "uniform":
        costs = np.ones(n, dtype=float) # assign the same cost to every candidate
    elif cost_scheme == "area":
        costs = areas/base_radius**2/np.pi # assign costs proportional to footprint area
    else:
        costs = (areas/base_radius**2/np.pi)*rng.uniform(0.5, 1.5, size=n) # add random variation to area based costs
    return SetCoverInstance.from_sets(sets, costs, m)


def instance_stats(inst: SetCoverInstance) -> dict:
    """calculate basic statistics for a set cover instance"""

    nnz = int(inst.A.nnz) # count the total number of coverage relationships
    set_sizes = np.diff(inst.A.indptr) # calculate the number of targets covered by each candidate
    return {
        "n": inst.n,
        "m": inst.m,
        "nnz": nnz,
        "density": nnz/(inst.n*inst.m) if inst.n*inst.m > 0 else 0.0,
        "d": int(set_sizes.max()) if inst.n > 0 else 0
    }
