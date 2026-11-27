import json
import orchard
from orchard.control import MsgType, decode_ctrl, encode_ctrl
from orchard.stats import NodeStats, StatsBoard
from orchard.ui.dashboard import ClusterView


def test_node_stats_ignores_missing_fields():
    stats = NodeStats()
    stats.update(step=3, loss=1.5)
    stats.update(sync_ms=12.0)
    assert stats.snapshot() == {"step": 3, "loss": 1.5, "sync_ms": 12.0}


def test_board_record_keeps_previous_values():
    board = StatsBoard(world_size=2)
    board.record(1, step=4, loss=2.0, hostname="beta")
    board.record(1, sync_ms=30.0)
    snap = board.snapshot()
    assert snap["steps"] == {1: 4}
    assert snap["loss"] == {1: 2.0}
    assert snap["sync_ms"] == {1: 30.0}
    assert snap["hostnames"] == {1: "beta"}


def test_mark_dead_bumps_epoch_once():
    board = StatsBoard(world_size=3)
    assert board._mark_dead(1) == (0, 2)
    assert board._mark_dead(1) is None
    snap = board.snapshot()
    assert snap["epoch"] == 1
    assert snap["dead_ranks"] == [1]


def test_cluster_view_reads_json_string_keys():
    board = StatsBoard(world_size=2)
    board.record(0, step=10, loss=1.0, sync_ms=20.0, hostname="alpha")
    board.record(1, step=10, loss=3.0, sync_ms=40.0, hostname="beta")
    wire = json.loads(json.dumps(board.snapshot()))

    view = ClusterView.from_stats(wire)
    assert [n.hostname for n in view.nodes] == ["alpha", "beta"]
    assert view.mean_loss == 2.0
    assert view.max_sync_ms == 40.0
    assert view.ring == "0 → 1 → 0"


def test_cluster_view_handles_no_stats():
    view = ClusterView.from_stats(None)
    assert view.nodes == ()
    assert view.mean_loss is None
    assert view.ring == ""


def test_report_advances_step_and_publishes(monkeypatch):
    board = StatsBoard(world_size=1)
    monkeypatch.setattr(orchard, "_coordinator", board)
    monkeypatch.setattr(orchard, "_step", 0)
    orchard.report(2.5)
    orchard.report(2.0)
    snap = board.snapshot()
    assert snap["steps"] == {0: 2}
    assert snap["loss"] == {0: 2.0}


def test_control_round_trip():
    raw = encode_ctrl(MsgType.HEARTBEAT, {"rank": 1, "loss": None})
    assert decode_ctrl(raw) == (MsgType.HEARTBEAT, {"rank": 1, "loss": None})
