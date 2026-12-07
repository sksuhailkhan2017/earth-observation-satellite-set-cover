import numpy as np
import pytest
from setcover.generator import generate, instance_stats

@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("cost_scheme", ["uniform", "area", "area_noise"])
@pytest.mark.parametrize("seed", range(5))
def test_generated_instances(clustered, cost_scheme, seed):
    inst = generate(n=50, m=30, density=0.1, clustered=clustered, cost_scheme=cost_scheme, seed=seed)
    assert inst.n == 50
    assert inst.m == 30
    assert inst.A.shape == (50, 30)
    assert len(inst.costs) == 50
    assert np.all(inst.costs > 0) # every candidate must have a positive cost
    assert np.all(np.isfinite(inst.costs))
    assert np.all(np.asarray(inst.A.sum(axis=0)).ravel() > 0) # every target must be covered
    inst.validate()

def test_reproducibility():
    first = generate(50, 30, 0.1, True, "area_noise", 42)
    second = generate(50, 30, 0.1, True, "area_noise", 42)
    assert np.array_equal(first.costs, second.costs)
    assert np.array_equal(first.A.indices, second.A.indices)
    assert np.array_equal(first.A.indptr, second.A.indptr) # identical seeds should generate identical instances

def test_different_seeds():
    first = generate(50, 30, 0.1, False, "area_noise", 42)
    second = generate(50, 30, 0.1, False, "area_noise", 43)
    assert not np.array_equal(first.costs, second.costs)

def test_uniform_costs():
    inst = generate(50, 30, 0.1, False, "uniform", 42)
    assert np.all(inst.costs == 1.0) # all candidates should have the same cost

def test_area_costs():
    inst = generate(50, 30, 0.1, False, "area", 42)
    assert np.all(inst.costs > 0)
    assert np.ptp(inst.costs) > 0 # different footprint sizes should produce different costs

def test_coverage_repair():
    inst = generate(5, 100, 0.001, False, "uniform", 42)
    coverage = np.asarray(inst.A.sum(axis=0)).ravel()
    assert np.all(coverage > 0) # even very sparse instances must cover every target

def test_instance_stats():
    inst = generate(50, 30, 0.1, False, "uniform", 42)
    stats = instance_stats(inst)
    assert stats["n"] == 50
    assert stats["m"] == 30
    assert stats["nnz"] == inst.A.nnz
    assert stats["density"] == pytest.approx(inst.A.nnz/(50*30))
    assert stats["d"] == max(len(inst.targets_of(i)) for i in range(inst.n))
    assert 0 < stats["density"] <= 1
    assert 1 <= stats["d"] <= inst.m

@pytest.mark.parametrize("n, m, density", [
    (0, 30, 0.1),
    (50, 0, 0.1),
    (50, 30, 0),
    (50, 30, 1.5)
])
def test_invalid_parameters(n, m, density):
    with pytest.raises(ValueError):
        generate(n, m, density, False, "uniform", 42)

def test_invalid_cost_scheme():
    with pytest.raises(ValueError):
        generate(50, 30, 0.1, False, "invalid", 42)
