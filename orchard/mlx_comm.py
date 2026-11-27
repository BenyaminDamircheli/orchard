"""Gradient packing: flatten to float32, reduce, cast back."""

from typing import NamedTuple
import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


class _Slot(NamedTuple):
    key: str
    shape: tuple[int, ...]
    dtype: mx.Dtype
    size: int


class _GradientPacker:
    def __init__(self) -> None:
        self._layout: list[_Slot] | None = None
        self._buf: np.ndarray | None = None

    @staticmethod
    def _leaves(tree) -> list[tuple[str, mx.array]]:
        return [(k, v) for k, v in tree_flatten(tree) if isinstance(v, mx.array)]

    def flatten(self, tree) -> np.ndarray:
        leaves = self._leaves(tree)
        if self._layout is None:
            self._layout = [_Slot(k, tuple(v.shape), v.dtype, v.size) for k, v in leaves]
            self._buf = np.empty(sum(s.size for s in self._layout), dtype=np.float32)

        if [k for k, _ in leaves] != [s.key for s in self._layout]:
            raise ValueError("Gradient tree structure changed between steps")

        offset = 0
        for (_, arr), slot in zip(leaves, self._layout):
            self._buf[offset : offset + slot.size] = np.array(arr.astype(mx.float32), copy=False).ravel()
            offset += slot.size
        return self._buf

    def unflatten(self, buf: np.ndarray, scale: float = 1.0):
        items = []
        offset = 0
        for slot in self._layout:
            arr = mx.array(buf[offset : offset + slot.size]).reshape(slot.shape)
            if scale != 1.0:
                arr = arr * scale
            items.append((slot.key, arr.astype(slot.dtype)))
            offset += slot.size
        return tree_unflatten(items)
