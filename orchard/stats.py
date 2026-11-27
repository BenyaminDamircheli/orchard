"""Per-node training stats shared by coordinators and the dashboard."""

import threading


class NodeStats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._fields: dict[str, float | int | None] = {"step": 0, "loss": None, "sync_ms": None}

    def update(self, **fields: float | int | None) -> None:
        with self._lock:
            self._fields.update({k: v for k, v in fields.items() if v is not None})

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._fields)


class StatsBoard:
    def __init__(self, world_size: int) -> None:
        self._lock = threading.Lock()
        self._epoch = 0
        self._live_ranks = list(range(world_size))
        self._dead_ranks: set[int] = set()
        self._step_counts: dict[int, int] = {}
        self._loss: dict[int, float] = {}
        self._sync_ms: dict[int, float] = {}
        self._hostnames: dict[int, str] = {}

    def record(
        self,
        rank: int,
        *,
        step: int | None = None,
        loss: float | None = None,
        sync_ms: float | None = None,
        hostname: str | None = None,
    ) -> None:
        with self._lock:
            for table, value in (
                (self._step_counts, step),
                (self._loss, loss),
                (self._sync_ms, sync_ms),
                (self._hostnames, hostname),
            ):
                if value is not None:
                    table[rank] = value

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "epoch": self._epoch,
                "live_ranks": list(self._live_ranks),
                "dead_ranks": sorted(self._dead_ranks),
                "steps": dict(self._step_counts),
                "loss": dict(self._loss),
                "sync_ms": dict(self._sync_ms),
                "hostnames": dict(self._hostnames),
            }

    def _mark_dead(self, rank: int) -> tuple[int, ...] | None:
        if rank not in self._live_ranks:
            return None
        self._live_ranks.remove(rank)
        self._dead_ranks.add(rank)
        self._epoch += 1
        return tuple(self._live_ranks)
