import numpy as np
import subprocess, ctypes, tempfile

def run_c_kernel(src, inputs, n):
    with open("kernel.c", "w") as f:
        f.write(src)

    with tempfile.NamedTemporaryFile(suffix="kernel.dylib") as tmp:
        subprocess.run(["clang", "-O3", "-dynamiclib", "-fPIC", "kernel.c", "-o", tmp.name], check=True)
        lib = ctypes.CDLL(tmp.name)
        fn = lib.kernel
        float_ptr = ctypes.POINTER(ctypes.c_float)
        # void kernel(float* out, const float* x0, ... , int n)
        fn.argtypes = [float_ptr] + [float_ptr] * len(inputs) + [ctypes.c_int]
        
        out = np.empty(n, dtype=np.float32)
        args = [
            out.ctypes.data_as(float_ptr),
            *(data.ctypes.data_as(float_ptr) for data in inputs.values()),
            out.size
        ]
        fn(*args)

    return out
