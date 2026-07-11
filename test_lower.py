import numpy as np
import pytest
from lower import index_expr


def eval_index_expr(expr, i):
    return eval(expr.replace("/", "//"), {}, {"i": i})


def expected_input_index(out_shape, in_shape, i):
    in_shape = (1,) * (len(out_shape) - len(in_shape)) + in_shape
    out_coord = np.unravel_index(i, out_shape)
    in_coord = tuple(0 if in_dim == 1 else coord for coord, in_dim in zip(out_coord, in_shape))
    return np.ravel_multi_index(in_coord, in_shape)


@pytest.mark.parametrize("out_shape, in_shape", [
    ((5,), (5,)),
    ((5,), (1,)),
    ((2, 3), (2, 3)),
    ((2, 3), (1, 3)),
    ((2, 3), (3,)),
    ((2, 3), (1,)),
    ((3, 2), (3, 1)),
    ((3, 2), (1, 1)),
    ((1, 4), (1, 4)),
    ((1, 4), (4,)),
    ((3, 1, 2), (1, 1, 2)),
    ((3, 2, 2), (1, 2, 1)),
    ((2, 3, 2), (1, 1, 2)),
    ((2, 1, 3), (1, 3)),
    ((2, 3, 4), (3, 1)),
    ((2, 3, 4), (1, 3, 1)),
    ((2, 3, 4), (1, 1, 1)),
    ((2, 2, 2), (2, 1, 2)),
    ((2, 2, 2), (2, 2, 1)),
    ((2, 2, 2, 2), (1, 2, 1, 2)),
    ((2, 3, 4, 5), (3, 1, 5)),
])
def test_index_expr_matches_broadcast_indexing(out_shape, in_shape):
    expr = index_expr(out_shape, in_shape)

    for i in range(np.prod(out_shape)):
        assert eval_index_expr(expr, i) == expected_input_index(out_shape, in_shape, i)
