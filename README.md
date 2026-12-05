# Scalable Optimization of Earth-Observation Satellite Constellations

Exact versus greedy approximation for weighted Set Cover.

DS8001 – Design of Algorithms and Programming for Massive Data, Fall 2026, Toronto Metropolitan University.
Authors: Toqa Alshwatreh, Suhail Khan.

## Overview

Given n candidate satellite observations, each with a cost and a footprint of ground targets it covers,
we select a minimum-cost subset that covers all m targets. This is the weighted Set Cover problem (NP-hard).

We compare three approaches on synthetic instances of increasing size:

1. **Exact** – integer program solved with SciPy `milp` (HiGHS), used as the baseline.
2. **Greedy** – our implementation, in a naive version and a lazy priority-queue version.
3. **Greedy + local improvement** – our implementation: redundancy removal followed by cost-reducing swaps.

We measure solution cost, gap to the optimum, running time and peak memory, and compare the observed
greedy ratio with its theoretical guarantee H(d).

## Requirements

- Python 3.11 or later (developed on 3.13)
- Dependencies pinned in `requirements.txt`

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## Project structure

```
src/setcover/        algorithms and instance code
experiments/         experiment runner and configuration files
analysis/            scripts that produce figures from results
tests/               unit tests (run with: pytest)
docs/                problem formulation, algorithm notes, decisions
results/             experiment outputs
figures/             generated plots
```

## Status

Work in progress.
