"""ASCII apple banner and shared CLI styling."""

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.align import Align
from .ui.theme import AMBER, APPLE, LEAF, MUTED


PALETTE = {
    "leaf": f"bold {LEAF}",
    "stem": "#6e4f1e",
    "shine": "bold #ffd1d1",
    "skin": f"bold {APPLE}",
    "skin_dim": "#a8322c",
    "accent": f"bold {APPLE}",
    "muted": MUTED,
    "ok": f"bold {LEAF}",
    "warn": f"bold {AMBER}",
    "bad": f"bold {APPLE}",
}


# Each line is a list of (text, style_key_or_None). Every line is 13 cols wide.
_APPLE: list[list[tuple[str, str | None]]] = [
    [("       ◖     ", "leaf")],
    [("      ╱      ", "stem")],
    [("   ", None), ("╭──┴──╮   ", "skin")],
    [("  ",  None), ("╱      ╲  ", "skin")],
    [(" ",   None), ("│",  "skin"), ("   ◌   ", "shine"), ("│ ", "skin")],
    [(" ",   None), ("│       │ ", "skin")],
    [("  ",  None), ("╲      ╱  ", "skin_dim")],
    [("   ", None), ("╲____╱    ", "skin_dim")],
]


def apple() -> Text:
    """Render the ASCII apple as a Rich Text block."""
    out = Text()
    for i, line in enumerate(_APPLE):
        for chunk, key in line:
            out.append(chunk, style=PALETTE[key] if key else None)
        if i != len(_APPLE) - 1:
            out.append("\n")
    return out


def glyph() -> Text:
    """Tiny one-line apple glyph for inline use."""
    t = Text()
    t.append("◖", style=PALETTE["leaf"])
    t.append("●", style=PALETTE["skin"])
    return t


def wordmark(version: str, subtitle: str | None = None) -> Text:
    t = Text()
    t.append("orchard", style=PALETTE["accent"])
    t.append("  ")
    t.append(f"v{version}", style=PALETTE["muted"])
    if subtitle:
        t.append("\n")
        t.append(subtitle, style=PALETTE["muted"])
    return t


def banner_panel(version: str, subtitle: str | None = None) -> Panel:
    body = Text()
    body.append_text(apple())
    body.append("\n\n")
    body.append_text(wordmark(version, subtitle or "distributed ML for Apple Silicon"))
    return Panel(
        Align.left(body),
        border_style=PALETTE["skin_dim"],
        padding=(1, 3),
        title=f"[{LEAF}]◖[/][bold {APPLE}]●[/] [bold]orchard[/]",
        title_align="left",
    )


def header_line(label: str, *, dim_extra: str | None = None) -> Text:
    """Compact one-line header: '  ◖●  orchard  <label>  <dim_extra>'.

    Both `label` and `dim_extra` accept Rich markup (e.g. '[dim cyan]uid[/]').
    """
    t = Text("  ")
    t.append_text(glyph())
    t.append("  ")
    t.append("orchard", style=PALETTE["accent"])
    t.append("  ")
    t.append_text(Text.from_markup(label, style="bold"))
    if dim_extra:
        t.append("  ")
        t.append_text(Text.from_markup(dim_extra, style=PALETTE["muted"]))
    return t


def print_banner(console: Console, version: str, subtitle: str | None = None) -> None:
    console.print()
    console.print(banner_panel(version, subtitle))
    console.print()
