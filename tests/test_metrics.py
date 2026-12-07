import numpy as np
import pytest
from setcover.instance import SetCoverInstance
from setcover.metrics import total_cost, is_feasible, harmonic, gap

def test_total_cost():
    inst = SetCoverInstance.from_sets([[0, 1], [1, 2], [0, 2]], [2.0, 3.0, 4.0], m=3)
    selected = np.array([0, 2])
    assert total_cost(inst, selected) == pytest.approx(6.0) # check the sum of the selected costs

def test_empty_selection_cost():
    inst = SetCoverInstance.from_sets([[0, 1]], [2.0], m=2)
    assert total_cost(inst, np.array([], dtype=int)) == 0.0 # selecting nothing should have zero cost

def test_feasible_solution():
    inst = SetCoverInstance.from_sets([[0, 1], [1, 2]], [2.0, 3.0], m=3)
    assert is_feasible(inst, np.array([0, 1])) # both candidates cover all targets

def test_infeasible_solution():
    inst = SetCoverInstance.from_sets([[0, 1], [1, 2]], [2.0, 3.0], m=3)
    assert not is_feasible(inst, np.array([0])) # target 2 is not covered

def test_empty_selection():
    inst = SetCoverInstance.from_sets([[0, 1]], [2.0], m=2)
    assert not is_feasible(inst, np.array([], dtype=int))

def test_harmonic():
    assert harmonic(0) == 0
    assert harmonic(1) == pytest.approx(1.0)
    assert harmonic(3) == pytest.approx(1+1/2+1/3)
    assert harmonic(5) == pytest.approx(1+1/2+1/3+1/4+1/5)

def test_invalid_harmonic():
    with pytest.raises(ValueError):
        harmonic(-1)

def test_gap():
    assert gap(12.0, 11.0) == pytest.approx(1/11)
    assert gap(11.0, 11.0) == pytest.approx(0.0)
    assert gap(15.0, 10.0) == pytest.approx(0.5)

def test_invalid_bound():
    assert np.isnan(gap(12.0, 0.0))
    assert np.isnan(gap(12.0, -1.0))
    assert np.isnan(gap(12.0, np.nan))
    assert np.isnan(gap(12.0, np.inf))
