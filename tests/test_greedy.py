import numpy as np
import pytest
from setcover.instance import SetCoverInstance
from setcover.greedy import greedy_naive, greedy_lazy
from setcover.generator import generate, instance_stats
from setcover.metrics import total_cost, is_feasible, harmonic
from setcover.exact import brute_force

def test_hand_example():
    sets = [[0, 1], [1, 2, 3], [0, 2, 4], [3, 4]]
    costs = [4.0, 5.0, 6.0, 3.0]
    inst = SetCoverInstance.from_sets(sets, costs, m=5)
    naive = greedy_naive(inst)
    lazy = greedy_lazy(inst)
    expected = np.array([3, 0, 1])
    assert np.array_equal(naive, expected)
    assert np.array_equal(lazy, expected)
    assert total_cost(inst, naive) == pytest.approx(12.0)
    assert total_cost(inst, lazy) == pytest.approx(12.0)
    assert is_feasible(inst, naive)
    assert is_feasible(inst, lazy)

def test_tie_breaking():
    inst = SetCoverInstance.from_sets([[0], [0], [1]], [1.0, 1.0, 1.0], m=2)
    expected = np.array([0, 2])
    assert np.array_equal(greedy_naive(inst), expected) # choose the smaller candidate index when scores are equal
    assert np.array_equal(greedy_lazy(inst), expected)

def test_empty_candidate():
    inst = SetCoverInstance.from_sets([[], [0, 1], [2]], [1.0, 2.0, 3.0], m=3)
    naive = greedy_naive(inst)
    lazy = greedy_lazy(inst)
    assert 0 not in naive # candidates covering no targets should never be selected
    assert 0 not in lazy
    assert np.array_equal(naive, lazy)
    assert is_feasible(inst, naive)
    assert is_feasible(inst, lazy)

def test_single_candidate():
    inst = SetCoverInstance.from_sets([[0, 1, 2]], [5.0], m=3)
    assert np.array_equal(greedy_naive(inst), np.array([0]))
    assert np.array_equal(greedy_lazy(inst), np.array([0]))

@pytest.mark.parametrize("seed", range(50))
def test_random_instances(seed):
    clustered = bool(seed % 2)
    cost_scheme = ["uniform", "area", "area_noise"][seed % 3]
    density = [0.05, 0.1, 0.2][(seed//3) % 3]
    inst = generate(10, 8, density, clustered, cost_scheme, seed)
    naive = greedy_naive(inst)
    lazy = greedy_lazy(inst)
    optimal = brute_force(inst) # calculate the true optimal solution for a small instance
    naive_cost = total_cost(inst, naive)
    lazy_cost = total_cost(inst, lazy)
    optimal_cost = total_cost(inst, optimal)
    d = instance_stats(inst)["d"]
    assert is_feasible(inst, naive)
    assert is_feasible(inst, lazy)
    assert np.array_equal(naive, lazy) # both algorithms should select the same candidates in the same order
    assert naive_cost == pytest.approx(lazy_cost)
    assert naive_cost >= optimal_cost-1e-9 # greedy should not be cheaper than the true optimal solution
    assert naive_cost <= harmonic(d)*optimal_cost+1e-9 # verify the theoretical approximation guarantee
    assert len(naive) == len(np.unique(naive)) # no candidate should be selected twice
    assert len(lazy) == len(np.unique(lazy))