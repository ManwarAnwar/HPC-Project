
import numpy as np

def elementwise_numpy(n=5_000_000, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.random(n, dtype=np.float64)
    a, b = 1.2345, 0.9876
    return np.sqrt(a * x + b)

def matmul_numpy(n=200, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.random((n, n), dtype=np.float64)
    B = rng.random((n, n), dtype=np.float64)
    return A @ B
