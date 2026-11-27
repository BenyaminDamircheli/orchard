import queue
import threading
import numpy as np
import pytest
from orchard.algorithms import ring
from orchard.algorithms.ring import RingAllReduce
from orchard._types import ReduceOp


class _Conn:
    def __init__(self, mailboxes, me, peer, blocking):
        self._out = mailboxes[(me, peer)]
        self._in = mailboxes[(peer, me)]
        self.is_blocking = blocking

    def send(self, buf):
        self._out.put(np.array(buf, copy=True))

    def recv(self, buf):
        np.copyto(buf, self._in.get(timeout=10).reshape(buf.shape))


class _Transport:
    def __init__(self, mailboxes, rank, blocking):
        self._mailboxes = mailboxes
        self._rank = rank
        self._blocking = blocking

    def connect(self, peer):
        return _Conn(self._mailboxes, self._rank, peer, self._blocking)


def _run_ring(ranks, fn, blocking=True, world_size=None):
    world_size = world_size or len(ranks)
    mailboxes = {(a, b): queue.Queue() for a in range(world_size) for b in range(world_size)}
    results, errors = {}, []

    def worker(rank):
        try:
            algo = RingAllReduce(rank, world_size, _Transport(mailboxes, rank, blocking), live_ranks=list(ranks))
            results[rank] = fn(algo, rank)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(r,)) for r in ranks]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors, errors
    return results


@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize("blocking", [True, False])
def test_all_reduce_sums_across_ranks(world_size, blocking):
    def fn(algo, rank):
        buf = np.arange(10, dtype=np.float32) + rank
        algo.all_reduce(buf, ReduceOp.SUM)
        return buf

    results = _run_ring(range(world_size), fn, blocking)
    expected = np.arange(10, dtype=np.float32) * world_size + sum(range(world_size))
    for buf in results.values():
        np.testing.assert_allclose(buf, expected)


def test_all_reduce_spans_multiple_slices(monkeypatch):
    monkeypatch.setattr(ring, "_SLICE_ELEMS", 7)

    def fn(algo, rank):
        buf = np.full((5, 11), rank + 1, dtype=np.float32)
        algo.all_reduce(buf, ReduceOp.MAX)
        return buf

    for buf in _run_ring(range(3), fn).values():
        np.testing.assert_array_equal(buf, np.full((5, 11), 3, dtype=np.float32))


def test_all_reduce_buffer_smaller_than_world():
    def fn(algo, rank):
        buf = np.array([rank + 1.0], dtype=np.float32)
        algo.all_reduce(buf)
        return buf

    for buf in _run_ring(range(4), fn).values():
        np.testing.assert_array_equal(buf, [10.0])


@pytest.mark.parametrize("world_size", [2, 3, 4])
def test_all_gather_orders_pieces_by_rank(world_size):
    def fn(algo, rank):
        return algo.all_gather(np.full(3, rank, dtype=np.uint8))

    expected = np.repeat(np.arange(world_size, dtype=np.uint8), 3)
    for result in _run_ring(range(world_size), fn).values():
        np.testing.assert_array_equal(result, expected)


def test_reformed_ring_with_gaps_in_ranks():
    live = [0, 2, 3]

    def fn(algo, rank):
        buf = np.full(6, float(rank), dtype=np.float32)
        algo.all_reduce(buf)
        gathered = algo.all_gather(np.array([rank], dtype=np.float32))
        return buf, gathered

    for buf, gathered in _run_ring(live, fn, world_size=4).values():
        np.testing.assert_array_equal(buf, np.full(6, 5.0))
        np.testing.assert_array_equal(gathered, [0.0, 2.0, 3.0])


def test_single_rank_is_a_no_op():
    algo = RingAllReduce(0, 1, transport=None)
    buf = np.ones(4, dtype=np.float32)
    algo.all_reduce(buf)
    np.testing.assert_array_equal(buf, np.ones(4))
    np.testing.assert_array_equal(algo.all_gather(buf), np.ones(4))
