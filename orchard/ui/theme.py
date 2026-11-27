"""Shared colors and branding, based on the Flexoki dark palette."""

from textual.theme import Theme

ACCENT = "#DA702C"
SUCCESS = "#879A39"
WARNING = "#D0A215"
ERROR = "#D14D41"
INFO = "#3AA99F"
TEXT = "#CECDC3"
MUTED = "#878580"
FRAME = "#403E3C"

ORCHARD_THEME = Theme(
    name="orchard",
    primary=ACCENT,
    secondary=SUCCESS,
    accent=ACCENT,
    success=SUCCESS,
    warning=WARNING,
    error=ERROR,
    foreground=TEXT,
    background="#100F0F",
    surface="#1C1B1A",
    panel="#282726",
    dark=True,
    variables={
        "frame": FRAME,
        "text-muted": MUTED,
        "footer-key-foreground": ACCENT,
    },
)

LOGO = f"[bold {ACCENT}]●[/] [bold]orchard[/]"
