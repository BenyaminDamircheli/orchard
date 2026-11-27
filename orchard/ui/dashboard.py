"""Live training dashboard."""

import os
import statistics
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import DataTable, Footer, RichLog, Sparkline, Static
from .theme import AMBER, APPLE, BRAND, LEAF, MUTED, ORCHARD_THEME, SKY

_HISTORY = 600
_RATE_WINDOW = 10.0
_QUIT_CONFIRM_SECONDS = 3.0


def quiet_progress_bars() -> None:
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    try:
        import tqdm.std
    except ImportError:
        return

    class _NoLock:
        def __init__(self, *a, **kw): pass
        def acquire(self, *a, **kw): return True
        def release(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass

    tqdm.std.TqdmDefaultWriteLock = _NoLock


def format_elapsed(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _int_keys(d: dict | None) -> dict[int, object]:
    return {int(k): v for k, v in (d or {}).items()}


@dataclass(frozen=True)
class Node:
    rank: int
    hostname: str
    alive: bool
    step: int
    loss: float | None
    sync_ms: float | None


@dataclass(frozen=True)
class ClusterView:
    epoch: int
    live_ranks: tuple[int, ...]
    nodes: tuple[Node, ...]

    @classmethod
    def from_stats(cls, stats: dict | None) -> "ClusterView":
        stats = stats or {}
        live = [int(r) for r in stats.get("live_ranks", [])]
        dead = [int(r) for r in stats.get("dead_ranks", [])]
        steps = _int_keys(stats.get("steps"))
        losses = _int_keys(stats.get("loss"))
        syncs = _int_keys(stats.get("sync_ms"))
        hosts = _int_keys(stats.get("hostnames"))
        nodes = tuple(
            Node(
                rank=r,
                hostname=str(hosts.get(r) or f"node-{r}"),
                alive=r in live,
                step=int(steps.get(r) or 0),
                loss=losses.get(r),
                sync_ms=syncs.get(r),
            )
            for r in sorted(set(live) | set(dead))
        )
        return cls(epoch=int(stats.get("epoch", 0)), live_ranks=tuple(live), nodes=nodes)

    def _live_values(self, attr: str) -> list[float]:
        return [getattr(n, attr) for n in self.nodes if n.alive and getattr(n, attr) is not None]

    @property
    def mean_loss(self) -> float | None:
        values = self._live_values("loss")
        return statistics.fmean(values) if values else None

    @property
    def mean_sync_ms(self) -> float | None:
        values = self._live_values("sync_ms")
        return statistics.fmean(values) if values else None

    @property
    def max_sync_ms(self) -> float | None:
        values = self._live_values("sync_ms")
        return max(values) if values else None

    def node(self, rank: int | None) -> Node | None:
        return next((n for n in self.nodes if n.rank == rank), None)

    @property
    def ring(self) -> str:
        if len(self.live_ranks) < 2:
            return ""
        return " → ".join(str(r) for r in (*self.live_ranks, self.live_ranks[0]))


class StatCard(Static):
    def __init__(self, label: str, *, id: str) -> None:
        super().__init__(id=id, classes="card")
        self.border_title = label

    def show(self, value: str, detail: str = "", detail_style: str = MUTED) -> None:
        text = Text(value, style="bold")
        text.append("\n")
        text.append(detail or " ", style=detail_style)
        self.update(text)


class OutputLog(RichLog):
    def __init__(self, **kwargs) -> None:
        super().__init__(wrap=True, markup=False, highlight=False, max_lines=5000, **kwargs)
        self._partial = ""

    def on_print(self, event: events.Print) -> None:
        self._partial += event.text
        *lines, self._partial = self._partial.split("\n")
        for line in lines:
            line = line.rsplit("\r", 1)[-1]
            if line.strip():
                self.write(Text(line, style=APPLE) if event.stderr else line)


class TrainingFinished(Message):
    def __init__(self, error: BaseException | None, trace: str = "") -> None:
        super().__init__()
        self.error = error
        self.trace = trace


class DashboardApp(App):
    TITLE = "orchard"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen { background: $background; padding: 1 2 0 2; layout: vertical; }
    #topbar { height: 1; }
    #brand { width: 1fr; }
    #status { width: auto; }
    #meta { color: $text-muted; height: 1; margin-bottom: 1; }
    #cards { height: 4; }
    .card {
        width: 1fr;
        height: 4;
        border: round $panel-lighten-2;
        border-title-color: $text-muted;
        padding: 0 1;
        margin-right: 1;
    }
    .card:last-of-type { margin-right: 0; }
    #middle { height: 12; }
    #chart-box {
        width: 3fr;
        border: round $panel-lighten-2;
        border-title-color: $text-muted;
        border-subtitle-color: $text-muted;
        padding: 0 1;
        margin-right: 1;
    }
    #loss-chart { height: 1fr; }
    #loss-chart > .sparkline--max-color { color: $primary; }
    #loss-chart > .sparkline--min-color { color: $secondary; }
    #chart-empty { height: 1fr; content-align: center middle; color: $text-muted; }
    #nodes {
        width: 4fr;
        border: round $panel-lighten-2;
        border-title-color: $text-muted;
        border-subtitle-color: $text-muted;
        background: $background;
    }
    #nodes > .datatable--header { color: $text-muted; background: $background; text-style: bold; }
    #output {
        height: 1fr;
        min-height: 5;
        border: round $panel-lighten-2;
        border-title-color: $text-muted;
        background: $background;
        padding: 0 1;
        scrollbar-size-vertical: 1;
    }
    #output:focus { border: round $primary; border-title-color: $primary; }
    Footer { background: $background; }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("o", "toggle_output", "Expand output"),
        Binding("escape", "minimize", show=False),
    ]

    def __init__(
        self,
        train_fn: Callable[[], object],
        get_state: Callable[[], dict | None],
        *,
        cluster: str,
        uid: str,
        rank: int | None,
        role: str,
        data_plane: str,
    ) -> None:
        super().__init__()
        self._train_fn = train_fn
        self._get_state = get_state
        self._cluster = cluster
        self._uid = uid
        self._rank = rank
        self._role = role
        self._data_plane = data_plane
        self._started = time.monotonic()
        self._finished_at: float | None = None
        self._loss_history: deque[float] = deque(maxlen=_HISTORY)
        self._step_samples: deque[tuple[float, int]] = deque()
        self._last_step = 0
        self._quit_armed_at = 0.0
        self.training_error: BaseException | None = None
        self.training_trace = ""

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Static(f"{BRAND}  [bold]{self._cluster}[/]  [{SKY}]{self._uid}[/]", id="brand")
            yield Static("", id="status")
        yield Static("", id="meta")
        with Horizontal(id="cards"):
            yield StatCard("step", id="card-step")
            yield StatCard("loss", id="card-loss")
            yield StatCard("sync", id="card-sync")
            yield StatCard("speed", id="card-speed")
        with Horizontal(id="middle"):
            with Vertical(id="chart-box"):
                yield Sparkline([], summary_function=statistics.fmean, id="loss-chart")
                yield Static("call orchard.report(loss) to plot loss", id="chart-empty")
            yield DataTable(id="nodes", cursor_type="none", show_cursor=False)
        yield OutputLog(id="output")
        yield Footer()

    def on_mount(self) -> None:
        self.register_theme(ORCHARD_THEME)
        self.theme = ORCHARD_THEME.name
        self.query_one("#chart-box").border_title = "loss"
        nodes = self.query_one("#nodes", DataTable)
        nodes.border_title = "nodes"
        nodes.add_columns("", "rank", "host", "step", "loss", "sync")
        output = self.query_one("#output", OutputLog)
        output.border_title = "output"
        self.begin_capture_print(output)

        self.set_interval(1.0, self._refresh)
        self._refresh()
        threading.Thread(target=self._run_training, name="orchard-training", daemon=True).start()

    def _run_training(self) -> None:
        try:
            self._train_fn()
        except BaseException as e:
            self.post_message(TrainingFinished(e, traceback.format_exc()))
        else:
            self.post_message(TrainingFinished(None))

    def on_training_finished(self, message: TrainingFinished) -> None:
        self._finished_at = time.monotonic()
        self.training_error = message.error
        self.training_trace = message.trace
        output = self.query_one("#output", OutputLog)
        if message.error is None:
            output.write(Text("✓ training complete — press q to exit", style=f"bold {LEAF}"))
        else:
            output.write(Text(f"✗ training failed: {message.error}", style=f"bold {APPLE}"))
            output.write(Text(message.trace.rstrip(), style=MUTED))
        self._refresh()

    @property
    def is_training(self) -> bool:
        return self._finished_at is None

    def _refresh(self) -> None:
        view = ClusterView.from_stats(self._get_state())
        me = view.node(self._rank)
        self._track_progress(view, me)
        self._render_status(me)
        self._render_meta(view)
        self._render_cards(view, me)
        self._render_chart()
        self._render_nodes(view)

    def _track_progress(self, view: ClusterView, me: Node | None) -> None:
        step = me.step if me else max((n.step for n in view.nodes), default=0)
        now = time.monotonic()
        if step != self._last_step:
            self._last_step = step
            if view.mean_loss is not None:
                self._loss_history.append(view.mean_loss)
        self._step_samples.append((now, step))
        while self._step_samples and now - self._step_samples[0][0] > _RATE_WINDOW:
            self._step_samples.popleft()

    def _steps_per_second(self) -> float | None:
        if len(self._step_samples) < 2:
            return None
        (t0, s0), (t1, s1) = self._step_samples[0], self._step_samples[-1]
        return (s1 - s0) / (t1 - t0) if t1 > t0 else None

    def _render_status(self, me: Node | None) -> None:
        end = self._finished_at or time.monotonic()
        elapsed = format_elapsed(end - self._started)
        if not self.is_training:
            label, color = ("✓ complete", LEAF) if self.training_error is None else ("✗ failed", APPLE)
        elif self._last_step == 0:
            label, color = ("● starting", AMBER)
        else:
            label, color = ("● training", LEAF)
        self.query_one("#status", Static).update(f"[bold {color}]{label}[/]  [dim]{elapsed}[/]")

    def _render_meta(self, view: ClusterView) -> None:
        live = len(view.live_ranks) or 1
        bits = [self._role]
        if self._rank is not None:
            bits.append(f"rank {self._rank}")
        bits.append(f"{live} node{'s' if live != 1 else ''}")
        bits.append(self._data_plane)
        if view.epoch:
            bits.append(f"epoch {view.epoch}")
        self.query_one("#meta", Static).update("  ·  ".join(bits))

    def _render_cards(self, view: ClusterView, me: Node | None) -> None:
        step = me.step if me else self._last_step
        self.query_one("#card-step", StatCard).show(f"{step:,}", "steps reported")

        loss = me.loss if me and me.loss is not None else view.mean_loss
        loss_card = self.query_one("#card-loss", StatCard)
        if loss is None:
            loss_card.show("—", "no loss reported yet")
        else:
            trend, style = self._loss_trend()
            loss_card.show(f"{loss:.4f}", trend, style)

        sync_card = self.query_one("#card-sync", StatCard)
        if view.mean_sync_ms is None:
            sync_card.show("—", "no sync yet")
        else:
            sync_card.show(f"{view.mean_sync_ms:.0f} ms", f"slowest {view.max_sync_ms:.0f} ms")

        rate = self._steps_per_second()
        speed_card = self.query_one("#card-speed", StatCard)
        if rate is None or not self.is_training:
            speed_card.show("—", "steps / second")
        else:
            speed_card.show(f"{rate:,.1f}", "steps / second")

    def _loss_trend(self) -> tuple[str, str]:
        history = list(self._loss_history)
        if len(history) < 2:
            return "cluster mean", MUTED
        window = history[-20:]
        delta = window[-1] - window[0]
        if abs(delta) < 1e-6:
            return "→ flat", MUTED
        arrow, style = ("▼", LEAF) if delta < 0 else ("▲", APPLE)
        return f"{arrow} {abs(delta):.4f} over last {len(window)}", style

    def _render_chart(self) -> None:
        has_data = len(self._loss_history) >= 2
        chart = self.query_one("#loss-chart", Sparkline)
        chart.display = has_data
        self.query_one("#chart-empty").display = not has_data
        box = self.query_one("#chart-box")
        if has_data:
            chart.data = list(self._loss_history)
            box.border_subtitle = f"min {min(self._loss_history):.4f}  ·  max {max(self._loss_history):.4f}"
        else:
            box.border_subtitle = ""

    def _render_nodes(self, view: ClusterView) -> None:
        table = self.query_one("#nodes", DataTable)
        table.clear()
        for node in view.nodes:
            is_me = node.rank == self._rank
            row_style = f"bold {APPLE}" if is_me else ("dim" if not node.alive else "")
            dot = Text("●", style=LEAF if node.alive else APPLE)
            host = Text(node.hostname, style=row_style)
            if is_me:
                host.append("  you", style=MUTED)
            table.add_row(
                dot,
                Text(str(node.rank), style=row_style),
                host,
                Text(f"{node.step:,}", style=row_style),
                Text("—" if node.loss is None or not node.alive else f"{node.loss:.4f}", style=row_style),
                Text("—" if node.sync_ms is None or not node.alive else f"{node.sync_ms:.0f} ms", style=row_style),
            )
        table.border_subtitle = f"ring {view.ring}" if view.ring else ""

    def action_toggle_output(self) -> None:
        if self.screen.maximized is not None:
            self.screen.minimize()
        else:
            self.screen.maximize(self.query_one("#output"))

    def action_minimize(self) -> None:
        self.screen.minimize()

    async def action_quit(self) -> None:
        now = time.monotonic()
        if self.is_training and now - self._quit_armed_at > _QUIT_CONFIRM_SECONDS:
            self._quit_armed_at = now
            self.notify("Training is still running. Press q again to stop it.", severity="warning")
            return
        self.exit()


def run_dashboard(
    train_fn: Callable[[], object],
    get_state: Callable[[], dict | None],
    *,
    cluster: str,
    uid: str,
    rank: int | None,
    role: str,
    data_plane: str,
) -> DashboardApp:
    app = DashboardApp(
        train_fn,
        get_state,
        cluster=cluster,
        uid=uid,
        rank=rank,
        role=role,
        data_plane=data_plane,
    )
    app.run()
    return app
