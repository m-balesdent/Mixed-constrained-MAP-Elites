# QD MAP-Elites (Mixed Variables + Constraints)

A small, readable Python implementation of **MAP-Elites** (Quality-Diversity) for optimization problems with:

- **Mixed variable types**: continuous, integer (ordered/discrete), categorical
- **Inequality constraints** (`g(x) <= tolerance`)
- **1D/2D QD archives** (feature maps) with plotting helpers
- **Snapshots and on-disk checkpoints** for post-treatment / long runs
- **Hot start** from a saved QD map (archive snapshot/checkpoint)

This repository is intentionally lightweight and teaching-oriented, while still being usable for experiments.

## Reference

This implementation follows the MAP-Elites idea (Algorithm 2 style) as used in:

> Brevault, L., & Balesdent, M. (2024). *Bayesian Quality-Diversity approaches for constrained optimization problems with mixed continuous, discrete and categorical variables*. Engineering Applications of Artificial Intelligence, 133, 108118.  
> https://doi.org/10.1016/j.engappai.2024.108118

## Features

- Mixed search space:
  - `Continuous(name, low, high)`
  - `Integer(name, low, high)` (ordered)
  - `Categorical(name, categories)` (unordered)
- MAP-Elites loop with random parent selection + mutation
- Feasibility-first archive insertion (feasible dominates infeasible)
- Configurable discrete mutation mode: `"distance"` or `"uniform"`
- QD map plotting (matplotlib)
- Colormap selection (`cmap=...`) and optional log-scale colormap (`log_scale=True` or `norm=...`)
- Convergence plotting (QD score / coverage / best objective)
- In-memory snapshots (`result.get_snapshot(...)`, `result.plot_map(...)`)
- Periodic checkpoint saving to disk (`checkpoint_every`, `checkpoint_path`)
- Plot directly from a saved checkpoint JSON (`ArchiveSnapshot.plot_json(...)`)

## Installation

### Local (from source)

```bash
pip install -e .
```

With plotting support:

```bash
pip install -e ".[plot]"
```

### Dependencies

- `numpy` (required)
- `matplotlib` (optional, for plotting)

## Quick start

```python
from qd import Continuous, Integer, Categorical, MAPElites

space = [
    Continuous("x", -2.0, 2.0),
    Continuous("y", -2.0, 2.0),
    Integer("n", 1, 5),
    Categorical("mode", ["low", "mid", "high"]),
]

def evaluate(genome):
    x = float(genome["x"])
    y = float(genome["y"])
    n = int(genome["n"])
    mode = str(genome["mode"])
    bias = {"low": -0.4, "mid": 0.0, "high": 0.6}[mode]

    objective = (x - 0.8) ** 2 + 0.6 * (y + 0.5) ** 2 + 0.08 * (n - 3) ** 2
    features = {"f1": x + 0.35 * y + 0.15 * n + bias, "f2": y - 0.2 * x}
    constraints = {"g1": x + y + 0.15 * n - 3.2, "g2": (x - 1.2) ** 2 + (y + 0.3) ** 2 - 2.0}
    return objective, features, constraints  # (objective, features, constraints)

me = MAPElites(
    space=space,
    evaluate=evaluate,
    feature_bounds={"f1": (-3.0, 4.0), "f2": (-3.0, 3.0)},
    feature_bins={"f1": 20, "f2": 20},
    initial_DoE_size=80,
    population_size=80,
    n_generations=60,
    minimize=True,
    seed=0,
)

result = me.run()
print(result.coverage, result.qd_score, result.best())

# Plot (requires matplotlib)
result.plot(cmap="viridis", annotate_best=True, save_path="qd_map.pdf")
result.plot_convergence(save_path="qd_convergence.pdf")
```

## Evaluation function contract

Your evaluation function must return:

```python
objective, features, constraints = evaluate(genome)
```

Where:

- `objective`: `float` scalar (minimized by default)
- `features`: `dict[str, float]` (QD descriptors / map axes)
- `constraints`: `dict[str, float]` with feasibility rule `g(x) <= constraint_tolerance`

Example:

```python
def evaluate(genome: dict):
    return (
        1.23,                 # objective
        {"f1": 0.1, "f2": 2}, # features
        {"g1": -0.2},         # constraints (<= 0 means feasible by default)
    )
```

## Checkpoints and snapshots (useful for long runs)

### In-memory snapshots (post-treatment during/after run)

```python
me = MAPElites(..., snapshot_every=20)
result = me.run()

snap = result.get_snapshot(20)
archive_20 = result.get_archive(20)
result.plot_map(20, cmap="viridis", save_path="qd_map_iter_20.pdf")
```

### Periodic checkpoints saved to disk (survive interruptions)

```python
me = MAPElites(
    ...,
    checkpoint_every=100,
    checkpoint_path="checkpoints/qd_{generation:05d}.json",
    checkpoint_on_final=True,
)
result = me.run()  # last checkpoint remains on disk if interrupted
```

Reload / plot a checkpoint:

```python
from qd import ArchiveSnapshot, MAPElitesResult

snap = ArchiveSnapshot.load_json("checkpoints/qd_00100.json")
archive = snap.to_archive()

ArchiveSnapshot.plot_json("checkpoints/qd_00100.json", cmap="viridis")
# or:
# MAPElitesResult.plot_checkpoint("checkpoints/qd_00100.json", cmap="viridis")
```

## Hot start from a saved QD map

```python
me = MAPElites(
    ...,
    initial_archive="checkpoints/qd_00100.json",
    initial_archive_mode="copy",  # or "reevaluate"
)
result = me.run()
```

- `"copy"`: imports elites directly (fast, no re-evaluation)
- `"reevaluate"`: re-runs `evaluate()` on imported genomes

## Plotting options

QD map plots support:

- `cmap`: matplotlib colormap name or colormap object
- `log_scale=True`: log colormap normalization (requires strictly positive objective values in plotted bins)
- `norm=...`: custom matplotlib normalization object (e.g. `LogNorm()`)

```python
result.plot(cmap="plasma", annotate_best=True)
result.plot_map(40, cmap="cividis", log_scale=False)

# From a checkpoint JSON
from qd import ArchiveSnapshot
ArchiveSnapshot.plot_json("qd_checkpoint.json", cmap="viridis", log_scale=False)
```

## Example

Run the included example:

```bash
python examples/mixed_qd_example.py
```

It demonstrates:
- mixed continuous/discrete/categorical variables
- 2 features and 2 constraints
- snapshots + checkpoint saving/reloading
- hot start from a saved QD map
- QD-map colormap selection

## Project structure

```text
.
├── qd/                  # library code
├── examples/            # runnable examples
├── docs/                # static HTML documentation (GitHub Pages friendly)
├── README.md
├── LICENSE
└── pyproject.toml
```

## Documentation

A lightweight static documentation page is available in `docs/index.html`.

If you enable GitHub Pages for this repository (Settings -> Pages -> Deploy from branch -> `/docs`), this page can be published as a simple project site.

## Notes / limitations

- Archive binning is **rectangular** (regular grid per feature).
- Only inequality constraints of the form `g(x) <= constraint_tolerance` are supported directly.
- For minimization, the reported QD score uses `sum(-objective)` over filled bins (offset `0` convention).
- This is a compact educational implementation (not a full-featured QD framework).

## License

MIT (see `LICENSE`).
