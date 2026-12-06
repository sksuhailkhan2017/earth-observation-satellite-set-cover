import numpy as np
import pytest
from setcover.instance import SetCoverInstance


def test_hand_example():
    sets = [[0, 1], [1, 2], [0, 2]]
    costs = [1.0, 2.0, 1.5]
    inst = SetCoverInstance.from_sets(sets, costs, m=3)

    assert inst.n == 3
    assert inst.m == 3
    assert np.array_equal(inst.targets_of(0), np.array([0, 1]))


def test_save_and_load(tmp_path):
    sets = [[0, 2], [1, 2, 3]]
    costs = [3.5, 4.0]
    inst = SetCoverInstance.from_sets(sets, costs, m=4)

    file_path = tmp_path / "x.npz"
    inst.save(file_path)
    loaded = SetCoverInstance.load(file_path)

    assert np.array_equal(loaded.A.indptr, inst.A.indptr)
    assert np.array_equal(loaded.A.indices, inst.A.indices)
    assert np.array_equal(loaded.costs, inst.costs)


def test_zero_cost_raises():
    with pytest.raises(ValueError):
        SetCoverInstance.from_sets([[0, 1], [1, 2]], [0.0, 1.0], m=3)


def test_uncovered_target_raises():
    with pytest.raises(ValueError):
        SetCoverInstance.from_sets([[0, 1], [1]], [1.0, 1.0], m=3)