from collections import defaultdict
from typing import Any, Callable, Iterable, List, Tuple, Dict
import random
import numpy as np

KV = Tuple[Any, Any]


# =========================================================
# Generic MapReduce Simulator
# =========================================================
def mapreduce(
    data: Iterable[Any],
    mapper: Callable[[Any], Iterable[KV]],
    reducer: Callable[[Any, List[Any]], Iterable[KV]],
) -> List[KV]:
    """Simple in-memory MapReduce simulator."""

    # Map Phase
    mapped: List[KV] = []
    for item in data:
        mapped.extend(list(mapper(item)))

    # Shuffle Phase (Group by key)
    grouped: Dict[Any, List[Any]] = defaultdict(list)
    for k, v in mapped:
        grouped[k].append(v)

    # Reduce Phase
    reduced: List[KV] = []
    for k, vs in grouped.items():
        reduced.extend(list(reducer(k, vs)))

    return reduced


# =========================================================
# 4.a Median of a Series of Random Integers
# =========================================================

def median_map_count(x: int):
    yield ("COUNT", 1)

def median_reduce_count(key: str, values: List[int]):
    yield ("N", sum(values))

def median_map_hist(x: int):
    yield (x, 1)

def median_reduce_hist(x: int, values: List[int]):
    yield (x, sum(values))

def compute_median_via_mapreduce(nums: List[int]) -> float:
    # Job 1: Count total elements
    out1 = mapreduce(nums, median_map_count, median_reduce_count)
    N = dict(out1)["N"]

    # Job 2: Build histogram
    out2 = mapreduce(nums, median_map_hist, median_reduce_hist)
    out2_sorted = sorted(out2, key=lambda kv: kv[0])

    if N % 2 == 1:
        target = N // 2
        cum = 0
        for value, freq in out2_sorted:
            cum += freq
            if cum > target:
                return float(value)
    else:
        t1 = N // 2 - 1
        t2 = N // 2
        cum = 0
        x1 = x2 = None
        for value, freq in out2_sorted:
            prev = cum
            cum += freq
            if x1 is None and prev <= t1 < cum:
                x1 = value
            if x2 is None and prev <= t2 < cum:
                x2 = value
            if x1 is not None and x2 is not None:
                break
        return (x1 + x2) / 2.0

    raise RuntimeError("Median not found")


# =========================================================
# 4.b Determinant of 3x3 Matrix
# =========================================================

def det3_map(A: np.ndarray):
    a, b, c = A[0]
    d, e, f = A[1]
    g, h, i = A[2]

    yield ("DET", a * (e * i - f * h))
    yield ("DET", -b * (d * i - f * g))
    yield ("DET", c * (d * h - e * g))

def det3_reduce(key: str, values: List[float]):
    yield ("determinant", float(sum(values)))

def determinant_3x3_mapreduce(A: np.ndarray) -> float:
    out = mapreduce([A], det3_map, det3_reduce)
    return dict(out)["determinant"]


# =========================================================
# 4.c Eigenvalues of 3x3 Matrix
# =========================================================

def eig3_map(A: np.ndarray):
    a, b, c = A[0]
    d, e, f = A[1]
    g, h, i = A[2]

    trace = a + e + i

    minor1 = a * e - b * d
    minor2 = a * i - c * g
    minor3 = e * i - f * h
    S = minor1 + minor2 + minor3

    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)

    yield ("trace", float(trace))
    yield ("S", float(S))
    yield ("det", float(det))

def eig3_reduce(key: str, values: List[float]):
    yield (key, float(values[0]))

def eigenvalues_3x3_mapreduce(A: np.ndarray):
    out = mapreduce([A], eig3_map, eig3_reduce)
    dct = dict(out)

    trace = dct["trace"]
    S = dct["S"]
    det = dct["det"]

    # Characteristic polynomial coefficients
    coeffs = [1.0, -trace, S, -det]

    roots = np.roots(coeffs)
    return roots


# =========================================================
# MAIN EXECUTION (Print Inputs + Outputs)
# =========================================================

if __name__ == "__main__":

    # ---------------- 4.a Median ----------------
    nums = [random.randint(0, 100) for _ in range(21)]

    print("===== 4.a MEDIAN =====")
    print("Input integers:")
    print(nums)
    print()

    mr_median = compute_median_via_mapreduce(nums)
    true_median = float(np.median(nums))

    print("Median (MapReduce):", mr_median)
    print("Median (NumPy check):", true_median)
    print("\n")


    # ---------------- 4.b Determinant ----------------
    A = np.array([[1, 2, 3],
                  [0, 4, 5],
                  [1, 0, 6]], dtype=float)

    print("===== 4.b DETERMINANT =====")
    print("Input matrix:")
    print(A)
    print()

    mr_det = determinant_3x3_mapreduce(A)
    true_det = float(np.linalg.det(A))

    print("Determinant (MapReduce):", mr_det)
    print("Determinant (NumPy check):", true_det)
    print("\n")


    # ---------------- 4.c Eigenvalues ----------------
    print("===== 4.c EIGENVALUES =====")
    print("Input matrix:")
    print(A)
    print()

    mr_eigs = eigenvalues_3x3_mapreduce(A)
    true_eigs = np.linalg.eigvals(A)

    print("Eigenvalues (MapReduce via cubic solve):")
    print(mr_eigs)
    print("\nEigenvalues (NumPy check):")
    print(true_eigs)
