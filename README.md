# HPC Optimization Demo: Vectorization & Cache-Friendly Access

This mini-project demonstrates **data structure optimization** in HPC through:
- Vectorized **NumPy** operations vs. **naïve Python loops** (elementwise & matrix multiply).
- **Cache-friendly** row-major access vs. cache-unfriendly column-wise access.

## How to run
```bash
python src/benchmark.py
```

## What you get
- `results.csv`, `speedups.csv`
- Figures in `figures/`:
  - `timings_bar.png`
  - `speedups_bar.png`

## Summary (auto-generated)
| group       | baseline   | compare   |   speedup |
|:------------|:-----------|:----------|----------:|
| cache       | row        | col       |   1.38761 |
| elementwise | naive      | numpy     |  11.98    |
| matmul      | naive      | numpy     |   9.85148 |