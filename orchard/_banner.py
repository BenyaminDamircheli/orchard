"""Banner, logo, and shared CLI styling."""

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from .ui.theme import ACCENT, ERROR, INFO, LOGO, MUTED, SUCCESS, WARNING


PALETTE = {
    "accent": f"bold {ACCENT}",
    "muted": MUTED,
    "id": INFO,
    "ok": f"bold {SUCCESS}",
    "warn": f"bold {WARNING}",
    "bad": f"bold {ERROR}",
}


def banner_panel(version: str, subtitle: str | None = None) -> Panel:
    body = Text.from_markup(LOGO)
    body.append(f"  v{version}", style=MUTED)
    body.append("\n")
    body.append(subtitle or "distributed ML for Apple Silicon", style=MUTED)
    return Panel(body, border_style=ACCENT, padding=(0, 2), expand=False)


def header_line(label: str, *, dim_extra: str | None = None) -> Text:
    t = Text("  ")
    t.append_text(Text.from_markup(LOGO))
    t.append("  ")
    t.append_text(Text.from_markup(label, style="bold"))
    if dim_extra:
        t.append("  ")
        t.append_text(Text.from_markup(dim_extra, style=MUTED))
    return t


def print_banner(console: Console, version: str, subtitle: str | None = None) -> None:
    console.print()
    console.print(banner_panel(version, subtitle))
    console.print()
