"""Tests for exact and brute-force Set Cover solvers."""

import numpy as np
import pytest
from setcover.exact import brute_force, solve_exact
from setcover.instance import SetCoverInstance  
import scipy.sparse as sp

def make_hand_instance() -> SetCoverInstance:
    """Create a small 4-candidate, 5-target hand-verifiable instance.

    Candidates (rows) x Targets (cols):
      0 (A): [1, 1, 0, 0, 0]  cost = 4
      1 (B): [0, 1, 1, 1, 0]  cost = 5
      2 (C): [1, 0, 1, 0, 1]  cost = 6
      3 (D): [0, 0, 0, 1, 1]  cost = 3

    Valid covers & costs:
      - {0, 1, 2}: covers {0,1,2,3,4}, cost = 4 + 5 + 6 = 15
      - {0, 1, 3}: covers {0,1,2,3,4}, cost = 4 + 5 + 3 = 12
      - {1, 2}:    covers {0,1,2,3,4}, cost = 5 + 6 = 11  <-- unique optimum
      - {2, 3}:    misses target 1
    """
    A = np.array(
        [
            [1, 1, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [1, 0, 1, 0, 1],
            [0, 0, 0, 1, 1],
        ],
        dtype=int,
    )
    costs = np.array([4.0, 5.0, 6.0, 3.0])
    return SetCoverInstance(costs, sp.csr_matrix(A))


def test_hand_example() -> None:
    """Verify solve_exact and brute_force match the hand-computed optimum of 11."""
    inst = make_hand_instance()
    expected_cost = 11.0

    selected_exact, status, lower_bound = solve_exact(inst)
    selected_bf = brute_force(inst)

    assert status == "optimal"
    assert np.sum(inst.costs[selected_exact]) == pytest.approx(expected_cost)
    assert np.sum(inst.costs[selected_bf]) == pytest.approx(expected_cost) 
    assert lower_bound == pytest.approx(expected_cost)
    assert np.all(inst.A[selected_exact].sum(axis=0) >= 1)


@pytest.mark.parametrize("seed", range(20))
def test_random_instances_match_brute_force(seed: int) -> None:
    """Compare solve_exact against brute_force across 20 random small instances."""
    rng = np.random.default_rng(seed)
    n, m = 10, 8

    A_base = (rng.random((n, m)) < 0.3).astype(int)
    costs_base = rng.uniform(1.0, 10.0, size=n)

    # Append 1 universal candidate (covers all targets at cost 100) to guarantee feasibility
    A = np.vstack([A_base, np.ones((1, m), dtype=int)])
    costs = np.append(costs_base, 100.0)

    inst = SetCoverInstance(costs, sp.csr_matrix(A))

    selected_exact, status, _ = solve_exact(inst)
    selected_bf = brute_force(inst)

    assert status == "optimal"
    # Every target must be covered
    assert np.all(inst.A[selected_exact].sum(axis=0) >= 1)
    assert np.all(inst.A[selected_bf].sum(axis=0) >= 1)
    # Optimal objective values must match
    assert np.sum(inst.costs[selected_exact]) == pytest.approx(np.sum(inst.costs[selected_bf]))


def test_brute_force_guard() -> None:
    """Ensure brute_force refuses instances larger than n = 15."""
    inst = SetCoverInstance(np.ones(16), sp.csr_matrix(np.ones((16, 4), dtype=int)))
    with pytest.raises(ValueError):
        brute_force(inst)