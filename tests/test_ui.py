import asyncio
import threading
from textual.widgets import DataTable
from orchard.stats import StatsBoard
from orchard.ui.dashboard import DashboardApp, OutputLog, format_elapsed
from orchard.ui.join import JoinApp, format_age


class _Browser:
    def __init__(self, clusters):
        self.clusters = clusters

    def get_clusters(self):
        return list(self.clusters)


def _board():
    board = StatsBoard(world_size=2)
    board.record(0, step=5, loss=2.0, sync_ms=40.0, hostname="alpha")
    board.record(1, step=5, loss=2.2, sync_ms=55.0, hostname="beta")
    return board


def _output_text(app) -> str:
    return "\n".join(line.text for line in app.query_one(OutputLog).lines)


async def _wait_until(pilot, predicate, attempts=50):
    for _ in range(attempts):
        if predicate():
            return
        await pilot.pause(0.05)
    raise AssertionError("condition not reached")


def _dashboard(train_fn, board):
    return DashboardApp(
        train_fn, board.snapshot,
        cluster="swift-pine", uid="a3f9", rank=0, role="coordinator", data_plane="wifi data plane",
    )


def test_dashboard_captures_prints_and_reports_completion():
    def train():
        print("hello from training")
        print("progress 50%", end="\r")
        print("progress 100%")

    async def scenario():
        app = _dashboard(train, _board())
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(pilot, lambda: app.training_error is None and not app.is_training)
            await _wait_until(pilot, lambda: "training complete" in _output_text(app))
            text = _output_text(app)
            assert "hello from training" in text
            assert "progress 100%" in text
            assert "progress 50%" not in text
            assert app.query_one("#nodes", DataTable).row_count == 2

    asyncio.run(scenario())


def test_dashboard_shows_training_errors():
    def train():
        raise RuntimeError("boom")

    async def scenario():
        app = _dashboard(train, _board())
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(pilot, lambda: not app.is_training)
            assert isinstance(app.training_error, RuntimeError)
            await _wait_until(pilot, lambda: "training failed: boom" in _output_text(app))

    asyncio.run(scenario())


def test_dashboard_quit_needs_confirmation_while_training():
    release = threading.Event()

    async def scenario():
        app = _dashboard(lambda: release.wait(5), _board())
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("q")
            await pilot.pause()
            assert app.is_running
            await pilot.press("q")
            await pilot.pause()
        release.set()

    asyncio.run(scenario())


def test_join_lists_clusters_and_returns_selection():
    clusters = [
        {"name": "swift-pine", "uid": "a3f9", "expected": "2", "script": "grpo.py", "hostname": "alpha"},
        {"name": "calm-fern", "uid": "b71c", "expected": "4", "script": "train.py", "hostname": "beta"},
    ]

    async def scenario():
        app = JoinApp(_Browser(clusters))
        async with app.run_test(size=(100, 30)) as pilot:
            table = app.query_one("#clusters", DataTable)
            assert table.row_count == 2
            await pilot.press("down")
            await pilot.press("enter")
        return app.selected_cluster

    assert asyncio.run(scenario())["uid"] == "b71c"


def test_join_shows_empty_state_and_quits_without_selection():
    async def scenario():
        app = JoinApp(_Browser([]))
        async with app.run_test(size=(100, 30)) as pilot:
            assert app.query_one("#empty").display
            assert not app.query_one("#clusters").display
            await pilot.press("enter")
            await pilot.press("q")
        return app.selected_cluster

    assert asyncio.run(scenario()) is None


def test_formatters():
    assert format_age(5) == "5s"
    assert format_age(125) == "2m"
    assert format_age(7300) == "2h"
    assert format_elapsed(65) == "01:05"
    assert format_elapsed(3725) == "1:02:05"
