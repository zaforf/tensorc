import numpy as np
import pytest
from tensor import Tensor, relu

@pytest.mark.parametrize("x_data, y_data", [
    ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]),
    ([-1.0, 0.0, 4.0], [2.0, -3.0, 0.0]),
    ([1e5, 2e5, 3e5], [0.5, 0.5, 0.5]),
    ([0.001, 0.002], [10.0, 20.0]),
])
def test_correctness_vs_numpy(x_data, y_data):
    x_np = np.array(x_data, dtype=np.float32)
    y_np = np.array(y_data, dtype=np.float32)
    a = Tensor(x_np)
    b = Tensor(y_np)

    c = relu(3.5 - a) * b
    expected = np.maximum(0.0, 3.5 - x_np) * y_np
    np.testing.assert_allclose(c.numpy(), expected, rtol=1e-5, atol=1e-5)

def test_scalar_ops():
    x_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    x = Tensor(x_np)

    res1 = x + 2
    np.testing.assert_allclose(res1.numpy(), x_np + 2.0, rtol=1e-5)
    res2 = 2 - x
    np.testing.assert_allclose(res2.numpy(), 2.0 - x_np, rtol=1e-5)

def test_repeated_input():
    x_np = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    x = Tensor(x_np)

    res = x + x
    np.testing.assert_allclose(res.numpy(), x_np + x_np, rtol=1e-5)

def test_length_mismatch_error():
    a = Tensor(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    b = Tensor(np.array([4.0, 5.0], dtype=np.float32))

    with pytest.raises(ValueError):
        res = a + b
        res.numpy()

def test_relu():
    x_np = np.array([-2.0, 0.0, 3.5], dtype=np.float32)
    x = Tensor(x_np)

    res = relu(x)
    np.testing.assert_allclose(res.numpy(), np.maximum(0.0, x_np), rtol=1e-5)
