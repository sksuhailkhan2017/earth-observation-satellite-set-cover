import numpy as np
import pytest
import scipy.sparse as sp
from setcover.instance import SetCoverInstance

from setcover.local_search import remove_redundant

def make_random_instance(seed):
    rng = np.random.default_rng(seed)
    n, m = 10, 8
    dense = rng.random((n, m)) < 0.3
    fallback = np.ones((1, m), dtype=bool)
    matrix = np.vstack([dense, fallback])
    A = sp.csr_matrix(matrix, dtype=np.int64)
    costs = np.append(rng.uniform(1.0, 10.0, size=n), 100.0)
    return SetCoverInstance(costs, A)

def make_hand_instance() -> SetCoverInstance:
    sets = [
        [0, 1],
        [1, 2, 3],
        [0, 2, 4],
        [3 ,4],
    ]
    costs = [4.0, 5.0, 6.0, 3.0]
    return SetCoverInstance.from_sets(sets, costs, m=5)


def test_removes_redundant_pick():
    inst = SetCoverInstance.from_sets([[1, 2], [0, 1], [2, 3]], [1.0, 1.2, 1.2], m=4)
    result = remove_redundant(inst, np.array([0, 1, 2]))
    assert np.array_equal(result, np.array([1, 2]))


def test_keeps_cheaper_of_identical():
    inst = SetCoverInstance.from_sets([[0, 1], [0, 1]], [3.0, 5.0], m=2)
    result = remove_redundant(inst, np.array([0, 1]))
    assert np.array_equal(result, np.array([0]))


def test_nothing_to_remove():
    inst = make_hand_instance()
    result = remove_redundant(inst, np.array([3, 0, 1]))
    assert np.array_equal(result, np.array([0, 1, 3]))


@pytest.mark.parametrize("seed", range(20))
def test_random_instances(seed: int):
    inst = make_random_instance(seed)
    result = remove_redundant(inst, np.arange(inst.n))
    assert np.all(inst.A[result].sum(axis=0) >= 1)
    assert inst.costs[result].sum() <= inst.costs.sum()
    for idx in range(len(result)):
        reduced = np.delete(result, idx)
        assert not np.all(inst.A[reduced].sum(axis=0) >= 1)


def test_invalid_input_raises():
    inst = SetCoverInstance.from_sets([[1, 2], [0, 1], [2, 3]], [1.0, 1.2, 1.2], m=4)
    with pytest.raises(ValueError):
        remove_redundant(inst, np.array([0]))