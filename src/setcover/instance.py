from dataclasses import dataclass
from pathlib import Path
import numpy as np
import scipy.sparse as sp


@dataclass
class SetCoverInstance:
    """Stores a weighted set cover problem instance with set costs and a sparse coverage matrix."""

    costs: np.ndarray
    A: sp.csr_matrix

    @property
    def n(self) -> int:
        """Return the number of candidate sets."""
        return self.A.shape[0]

    @property
    def m(self) -> int:
        """Return the number of targets in the universe."""
        return self.A.shape[1]

    def targets_of(self, j: int) -> np.ndarray:
        """Return the target indices covered by set j."""
        return self.A.indices[self.A.indptr[j] : self.A.indptr[j + 1]]

    def validate(self) -> None:
        """Check that costs are positive and finite and every target is covered."""
        if self.costs.ndim != 1:
            raise ValueError("costs must be a 1D array")
        if len(self.costs) != self.n:
            raise ValueError(f"costs length ({len(self.costs)}) must match number of sets ({self.n})")
        if not np.all(np.isfinite(self.costs) & (self.costs > 0)):
            raise ValueError("all costs must be finite and strictly positive")
        if np.any(np.asarray(self.A.sum(axis=0)).ravel() == 0):
            raise ValueError("every target must be covered by at least one set")

    @classmethod
    def from_sets(cls, sets: list[list[int]], costs: np.ndarray | list[float], m: int) -> "SetCoverInstance":
        """Construct and validate a SetCoverInstance from a list of target index lists."""
        unique_sets = []
        for s in sets:
            u = np.unique(np.asarray(s, dtype=np.int64))
            if np.any((u < 0) | (u >= m)):
                raise ValueError(f"target indices must be in range [0, {m})")
            unique_sets.append(u)

        lengths = [len(u) for u in unique_sets]
        indptr = np.concatenate(([0], np.cumsum(lengths)))
        indices = np.concatenate(unique_sets) if unique_sets else np.empty(0, dtype=np.int64)
        data = np.ones(len(indices), dtype=np.int8)
        A = sp.csr_matrix((data, indices, indptr), shape=(len(sets), m))

        inst = cls(np.asarray(costs, dtype=float), A)
        inst.validate()
        return inst

    def save(self, path: str | Path) -> None:
        """Save the instance arrays to a compressed .npz file."""
        np.savez_compressed(
            path,
            indptr=self.A.indptr,
            indices=self.A.indices,
            shape=np.array(self.A.shape),
            costs=self.costs,
        )

    @classmethod
    def load(cls, path: str | Path) -> "SetCoverInstance":
        """Load and validate a SetCoverInstance from a compressed .npz file."""
        with np.load(path) as f:
            indptr = f["indptr"]
            indices = f["indices"]
            shape = tuple(f["shape"])
            data = np.ones(len(indices), dtype=np.int8)
            A = sp.csr_matrix((data, indices, indptr), shape=shape)
            inst = cls(f["costs"], A)
            inst.validate()
            return inst