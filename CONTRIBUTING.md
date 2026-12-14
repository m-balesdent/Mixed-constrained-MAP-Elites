# Contributing

Thanks for your interest in improving this MAP-Elites toolbox.

## Development setup

```bash
pip install -e ".[plot,dev]"
```

## Quick checks

```bash
python -m py_compile qd/*.py examples/*.py
python examples/mixed_qd_example.py
```

## Guidelines

- Keep the code readable and well-documented (this project is also meant for learning).
- Prefer small, focused changes.
- If you add a feature, update:
  - `README.md`
  - `docs/index.html` (if user-facing)
  - `examples/` (when relevant)

## Reporting issues

Please include:
- Python version
- OS
- minimal reproducible example
- expected vs actual behavior
- full traceback (if any)
