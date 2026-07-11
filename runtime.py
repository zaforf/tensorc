import numpy as np
import subprocess, ctypes, os, hashlib

def compile_or_load(src, cache_dir=".kernel_cache"):
    os.makedirs(cache_dir, exist_ok=True)

    src_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()
    kernel_path = os.path.join(cache_dir, f"kernel_{src_hash}.c")
    lib_path = os.path.join(cache_dir, f"kernel_{src_hash}.dylib")
    if os.path.isfile(lib_path):
        return ctypes.CDLL(lib_path)

    with open(kernel_path, "w") as f:
        f.write(src)
    if not os.path.isfile(lib_path):
        subprocess.run(["clang", "-O3", "-dynamiclib", "-fPIC", kernel_path, "-o", lib_path], check=True)
    return ctypes.CDLL(lib_path)

def run_c_kernel(src, inputs, shape):
    lib = compile_or_load(src)
    fn = lib.kernel
    float_ptr = ctypes.POINTER(ctypes.c_float)
    fn.argtypes = [float_ptr] + [float_ptr] * len(inputs) + [ctypes.c_int]
    fn.restype = None
    
    out = np.empty(shape, dtype=np.float32)
    contiguous_inputs = [np.ascontiguousarray(x, dtype=np.float32) for x in inputs.values()]
    args = [
        out.ctypes.data_as(float_ptr),
        *(x.ctypes.data_as(float_ptr) for x in contiguous_inputs),
        out.size
    ]
    fn(*args)
    return out
