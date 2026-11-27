import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from orchard.mlx_comm import _GradientPacker


class _ListModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)]
        self.head = nn.Linear(2, 1)

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


def _grads():
    model = _ListModel()
    loss_and_grad = nn.value_and_grad(model, lambda m, x: m(x).sum())
    _, grads = loss_and_grad(model, mx.ones((3, 4)))
    mx.eval(grads)
    return model, grads


def test_flatten_includes_parameters_inside_lists():
    model, grads = _grads()
    buf = _GradientPacker().flatten(grads)
    n_params = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    assert buf.size == n_params
    assert np.any(buf != 0)


def test_round_trip_preserves_structure_and_values():
    _, grads = _grads()
    packer = _GradientPacker()
    restored = packer.unflatten(packer.flatten(grads).copy(), scale=0.5)

    original = dict(tree_flatten(grads))
    for key, value in tree_flatten(restored):
        np.testing.assert_allclose(np.array(value), np.array(original[key]) * 0.5, rtol=1e-6)
        assert value.dtype == original[key].dtype
    assert len(restored["layers"]) == 3


def test_round_trip_keeps_half_precision_dtype():
    grads = {"w": mx.ones((2, 2), dtype=mx.float16)}
    packer = _GradientPacker()
    restored = packer.unflatten(packer.flatten(grads))
    assert restored["w"].dtype == mx.float16


def test_optimizer_accepts_unflattened_grads():
    import mlx.optimizers as optim
    model, grads = _grads()
    packer = _GradientPacker()
    averaged = packer.unflatten(packer.flatten(grads), scale=1.0)
    optim.SGD(learning_rate=0.1).update(model, averaged)
    mx.eval(model.parameters())


def test_changed_structure_is_rejected():
    packer = _GradientPacker()
    packer.flatten({"a": mx.ones(2)})
    with pytest.raises(ValueError):
        packer.flatten({"b": mx.ones(2)})
