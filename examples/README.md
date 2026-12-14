# Examples

## `mixed_qd_example.py`

A single end-to-end example showing the main features of the toolbox:

- mixed variables (continuous + integer + categorical)
- 2 feature descriptors (2D QD map)
- 2 inequality constraints
- in-memory snapshots
- periodic checkpoint saving to disk
- hot start from a saved QD map/checkpoint
- QD-map colormap selection (`cmap=...`)

Run from the repository root:

```bash
python examples/mixed_qd_example.py
```

The script prints a summary and (if `matplotlib` is installed) saves plots in the `examples/` folder.
