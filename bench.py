import numpy as np
import os, time, shutil
from tensor import Tensor, relu

NUM_ELEMS = 10_000_000
NUM_RUNS = 100
CACHE_DIR = ".kernel_cache"
rng = np.random.default_rng(0)

a_np = rng.standard_normal(NUM_ELEMS, dtype=np.float32)
b_np = rng.standard_normal(NUM_ELEMS, dtype=np.float32)
c_np = rng.standard_normal(NUM_ELEMS, dtype=np.float32)

if os.path.exists(CACHE_DIR):
    shutil.rmtree(CACHE_DIR)

a, b, c = Tensor(a_np), Tensor(b_np), Tensor(c_np)
expr = relu(a * 2 + b / 3 - c * 4 + 1)

t0 = time.perf_counter()
out = expr.numpy()
t1 = time.perf_counter()
print(f"{'cold call:':<12} {t1 - t0:.4f}s")

cached_times = []
for _ in range(NUM_RUNS):
    t0 = time.perf_counter()
    out = expr.numpy()
    t1 = time.perf_counter()
    cached_times.append(t1 - t0)

print(f"{'cached:':<12} min: {np.min(cached_times):.4f}s | median: {np.median(cached_times):.4f}s | max: {np.max(cached_times):.4f}s | mean: {np.mean(cached_times):.4f}s")

numpy_times, expected = [], 0
for _ in range(NUM_RUNS):
    t0 = time.perf_counter()
    expected = np.maximum(a_np * 2 + b_np / 3 - c_np * 4 + 1, 0)
    t1 = time.perf_counter()
    numpy_times.append(t1 - t0)

print(f"{'numpy:':<12} min: {np.min(numpy_times):.4f}s | median: {np.median(numpy_times):.4f}s | max: {np.max(numpy_times):.4f}s | mean: {np.mean(numpy_times):.4f}s")
np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)
