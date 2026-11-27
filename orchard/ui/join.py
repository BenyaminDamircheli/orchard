"""Interactive picker for nearby clusters."""

import time
from typing import Protocol
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.widgets import DataTable, Footer, Static
from .theme import AMBER, BRAND, ORCHARD_THEME, SKY

_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


class ClusterBrowser(Protocol):
    def get_clusters(self) -> list[dict]: ...


def format_age(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m"
    return f"{seconds // 3600}h"


def _describe(cluster: dict) -> Text:
    size = cluster.get("expected", "?")
    text = Text()
    text.append(cluster.get("name", "?"), style="bold")
    text.append(f"  {cluster.get('uid', '?')}\n", style=SKY)
    text.append("runs ", style="dim")
    text.append(cluster.get("script", "?"), style="bold")
    text.append(f" across {size} Macs, started by ", style="dim")
    text.append(cluster.get("hostname", "?"))
    text.append("\n\n")
    text.append("Joining downloads this script and runs it on this Mac. ", style=AMBER)
    text.append("Only join clusters you trust.", style="dim")
    return text


class JoinApp(App):
    TITLE = "orchard"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen { background: $background; padding: 1 2 0 2; }
    #topbar { height: 1; }
    #brand { width: 1fr; }
    #scan { width: auto; color: $text-muted; }
    #hint { color: $text-muted; height: 1; margin-bottom: 1; }
    #clusters {
        height: 1fr;
        border: round $panel-lighten-2;
        border-title-color: $text-muted;
        background: $background;
    }
    #clusters:focus { border: round $primary; border-title-color: $primary; }
    #clusters > .datatable--header { color: $text-muted; background: $background; text-style: bold; }
    #clusters > .datatable--cursor { background: $primary 30%; color: $foreground; text-style: bold; }
    #empty {
        height: 1fr;
        border: round $panel-lighten-2;
        border-title-color: $text-muted;
        content-align: center middle;
        text-align: center;
        color: $text-muted;
    }
    #details {
        height: auto;
        min-height: 5;
        border: round $panel-lighten-2;
        border-title-color: $text-muted;
        padding: 0 1;
        margin-bottom: 1;
    }
    Footer { background: $background; }
    """

    BINDINGS = [
        Binding("enter", "join", "Join", priority=True),
        Binding("q,escape", "quit", "Quit"),
    ]

    def __init__(self, browser: ClusterBrowser, transport: str = "p2p") -> None:
        super().__init__()
        self._browser = browser
        self._transport = transport
        self._clusters: list[dict] = []
        self._first_seen: dict[str, float] = {}
        self._frame = 0
        self.selected_cluster: dict | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Static(f"{BRAND}  [bold]join a cluster[/]", id="brand")
            yield Static("", id="scan")
        medium = "over AirDrop (AWDL)" if self._transport == "p2p" else "on this network"
        yield Static(f"Looking for Macs running [b]orchard start[/] {medium}.", id="hint")

        table = DataTable(id="clusters", cursor_type="row", zebra_stripes=False)
        table.border_title = "nearby clusters"
        table.add_column("name", key="name")
        table.add_column("id", key="uid")
        table.add_column("script", key="script")
        table.add_column("size", key="size")
        table.add_column("host", key="host")
        table.add_column("seen", key="seen")
        yield table

        empty = Static(
            "[b]No clusters yet[/]\n\n"
            "On another Mac, start one with\n"
            "[b $foreground]orchard start train.py -n 2[/]",
            id="empty",
        )
        empty.border_title = "nearby clusters"
        yield empty

        details = Static("", id="details")
        details.border_title = "selected"
        yield details
        yield Footer()

    def on_mount(self) -> None:
        self.register_theme(ORCHARD_THEME)
        self.theme = ORCHARD_THEME.name
        self.set_interval(1.0, self._refresh_clusters)
        self.set_interval(0.1, self._tick_spinner)
        self._refresh_clusters()
        self._tick_spinner()

    def _tick_spinner(self) -> None:
        self._frame = (self._frame + 1) % len(_SPINNER)
        count = len(self._clusters)
        found = f"{count} found" if count else "scanning"
        self.query_one("#scan", Static).update(f"[$secondary]{_SPINNER[self._frame]}[/] {found}")

    def _selected_uid(self) -> str | None:
        table = self.query_one("#clusters", DataTable)
        if not self._clusters or table.row_count == 0:
            return None
        row = min(table.cursor_row, len(self._clusters) - 1)
        return self._clusters[row].get("uid")

    def _refresh_clusters(self) -> None:
        keep_uid = self._selected_uid()
        now = time.time()
        self._clusters = self._browser.get_clusters()
        for c in self._clusters:
            self._first_seen.setdefault(c.get("uid", ""), float(c.get("started", now)))

        table = self.query_one("#clusters", DataTable)
        table.clear()
        for c in self._clusters:
            uid = c.get("uid", "?")
            table.add_row(
                Text(c.get("name", "?"), style="bold"),
                Text(uid, style=SKY),
                c.get("script", "?"),
                f"{c.get('expected', '?')} Macs",
                Text(c.get("hostname", "?"), style="dim"),
                Text(format_age(now - self._first_seen.get(uid, now)), style="dim"),
                key=uid,
            )

        has_clusters = bool(self._clusters)
        table.display = has_clusters
        self.query_one("#empty").display = not has_clusters
        self.query_one("#details").display = has_clusters
        if has_clusters:
            uids = [c.get("uid") for c in self._clusters]
            table.move_cursor(row=uids.index(keep_uid) if keep_uid in uids else 0)
            table.focus()
        self._show_details()

    def _show_details(self) -> None:
        uid = self._selected_uid()
        cluster = next((c for c in self._clusters if c.get("uid") == uid), None)
        if cluster is not None:
            self.query_one("#details", Static).update(_describe(cluster))

    def on_data_table_row_highlighted(self, _event: DataTable.RowHighlighted) -> None:
        self._show_details()

    def on_data_table_row_selected(self, _event: DataTable.RowSelected) -> None:
        self.action_join()

    def action_join(self) -> None:
        uid = self._selected_uid()
        if uid is None:
            self.bell()
            return
        self.selected_cluster = next(c for c in self._clusters if c.get("uid") == uid)
        self.exit()

    async def action_quit(self) -> None:
        self.selected_cluster = None
        self.exit()
