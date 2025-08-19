
import time, math, statistics
import numpy as np, pandas as pd
from pathlib import Path
from naive_loops import elementwise_naive, matmul_naive, row_wise_sum, col_wise_sum
from optimized_numpy import elementwise_numpy, matmul_numpy

BASE = Path(__file__).resolve().parents[1]
FIG = BASE / "figures"
FIG.mkdir(exist_ok=True, parents=True)

def time_fn(fn, repeat=3):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter()-t0)
    return times

benchmarks = [
    {"name":"Elementwise Naïve (5e6)", "group":"elementwise", "impl":"naive", "fn": lambda: elementwise_naive(5_000_000)},
    {"name":"Elementwise NumPy (5e6)", "group":"elementwise", "impl":"numpy", "fn": lambda: elementwise_numpy(5_000_000)},
    {"name":"MatMul Naïve (200x200)", "group":"matmul", "impl":"naive", "fn": lambda: matmul_naive(200)},
    {"name":"MatMul NumPy (200x200)", "group":"matmul", "impl":"numpy", "fn": lambda: matmul_numpy(200)},
    {"name":"Row-wise Sum (5000x2000)", "group":"cache", "impl":"row", "fn": lambda: row_wise_sum(5000, 2000)},
    {"name":"Column-wise Sum (5000x2000)", "group":"cache", "impl":"col", "fn": lambda: col_wise_sum(5000, 2000)},
]

def run():
    recs = []
    for b in benchmarks:
        times = time_fn(b["fn"], repeat=3)
        recs.append({
            "name": b["name"],
            "group": b["group"],
            "impl": b["impl"],
            "times": times,
            "time_mean_s": float(np.mean(times)),
            "time_std_s": float(np.std(times, ddof=1)) if len(times) >= 2 else 0.0,
        })
    df = pd.DataFrame(recs).sort_values(["group","impl"]).reset_index(drop=True)
    df.to_csv(BASE/"results.csv", index=False)

    # Speedups
    rows = []
    for grp in df["group"].unique():
        sub = df[df["group"]==grp]
        if grp == "cache":
            row = float(sub[sub["impl"]=="row"]["time_mean_s"])
            col = float(sub[sub["impl"]=="col"]["time_mean_s"])
            rows.append({"group":grp,"baseline":"row","compare":"col","speedup": col/row if row>0 else float('nan')})
        else:
            naive = float(sub[sub["impl"]=="naive"]["time_mean_s"])
            numpy = float(sub[sub["impl"]=="numpy"]["time_mean_s"])
            rows.append({"group":grp,"baseline":"naive","compare":"numpy","speedup": naive/numpy if numpy>0 else float('nan')})
    pd.DataFrame(rows).to_csv(BASE/"speedups.csv", index=False)

if __name__ == "__main__":
    run()
