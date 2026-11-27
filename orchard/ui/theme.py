"""Shared colors and branding for the CLI and terminal apps."""

from textual.theme import Theme

APPLE = "#e5534b"
LEAF = "#57ab5a"
AMBER = "#d9a13b"
SKY = "#6cb6ff"
INK = "#e6e6e6"
MUTED = "#8b8b8b"

ORCHARD_THEME = Theme(
    name="orchard",
    primary=APPLE,
    secondary=LEAF,
    accent=SKY,
    success=LEAF,
    warning=AMBER,
    error=APPLE,
    foreground=INK,
    background="#121212",
    surface="#181818",
    panel="#222222",
    dark=True,
)

BRAND = f"[{LEAF}]◖[/][bold {APPLE}]●[/]  [bold {APPLE}]orchard[/]"
