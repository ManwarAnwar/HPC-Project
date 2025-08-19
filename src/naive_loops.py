
import math
import numpy as np

def elementwise_naive(n=5_000_000, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.random(n, dtype=np.float64)
    a, b = 1.2345, 0.9876
    y = np.empty_like(x)
    for i in range(n):
        y[i] = math.sqrt(a * x[i] + b)
    return y

def matmul_naive(n=200, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.random((n, n), dtype=np.float64)
    B = rng.random((n, n), dtype=np.float64)
    C = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for k in range(n):
            aik = A[i, k]
            for j in range(n):
                C[i, j] += aik * B[k, j]
    return C

def row_wise_sum(n=5000, m=2000, seed=7):
    rng = np.random.default_rng(seed)
    A = rng.random((n, m), dtype=np.float64)
    s = 0.0
    for i in range(n):
        row = A[i, :]
        for j in range(m):
            s += row[j]
    return s

def col_wise_sum(n=5000, m=2000, seed=7):
    rng = np.random.default_rng(seed)
    A = rng.random((n, m), dtype=np.float64)
    s = 0.0
    for j in range(m):
        for i in range(n):
            s += A[i, j]
    return s
