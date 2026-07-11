import numpy as np
import pytest
from tensor import Tensor, relu

@pytest.mark.parametrize("x_data, y_data", [
    ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]),
    ([-1.0, 0.0, 4.0], [2.0, -3.0, 0.0]),
    ([1e5, 2e5, 3e5], [0.5, 0.5, 0.5]),
    ([0.001, 0.002], [10.0, 20.0]),
    (
        [[1.0, 2.0, 3.0], [-1.0, 0.0, 4.0]],
        [[4.0, 5.0, 6.0], [2.0, -3.0, 0.5]],
    ),
    (
        [[1.0, -2.0], [0.0, 3.0], [4.0, -5.0]],
        [[0.5, 2.0], [-3.0, 4.0], [1.5, -0.25]],
    ),
])
def test_correctness_vs_numpy(x_data, y_data):
    x_np = np.array(x_data, dtype=np.float32)
    y_np = np.array(y_data, dtype=np.float32)
    a = Tensor(x_np)
    b = Tensor(y_np)

    res = relu(3.5 - a) * b + 2
    expected = np.maximum(0.0, 3.5 - x_np) * y_np + 2.0
    out = res.numpy()

    assert out.shape == x_np.shape
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)

@pytest.mark.parametrize("x_shape, y_shape", [
    ((2, 3), (3,)),
    ((2, 3), (2, 1)),
    ((2, 3, 4), (3, 1)),
    ((2, 3, 4), (1, 3, 1)),
    ((2, 3, 4), (1, 1, 1)),
])
def test_broadcast_correctness_vs_numpy(x_shape, y_shape):
    x_np = np.arange(np.prod(x_shape), dtype=np.float32).reshape(x_shape)
    y_np = np.arange(np.prod(y_shape), dtype=np.float32).reshape(y_shape) + 1.0
    a = Tensor(x_np)
    b = Tensor(y_np)

    res = relu(a + b * 2 - 5)
    expected = np.maximum(0.0, x_np + y_np * 2.0 - 5.0)
    out = res.numpy()

    assert out.shape == expected.shape
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)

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

@pytest.mark.parametrize("left_shape, right_shape", [
    ((3,), (2,)),
    ((2, 3), (3, 2)),
    ((2, 2, 3), (4, 1, 3))
])
def test_shape_mismatch_error(left_shape, right_shape):
    a = Tensor(np.ones(left_shape, dtype=np.float32))
    b = Tensor(np.ones(right_shape, dtype=np.float32))

    with pytest.raises(ValueError):
        res = a + b
        res.numpy()

def test_relu():
    x_np = np.array([-2.0, 0.0, 3.5], dtype=np.float32)
    x = Tensor(x_np)

    res = relu(x)
    np.testing.assert_allclose(res.numpy(), np.maximum(0.0, x_np), rtol=1e-5)
