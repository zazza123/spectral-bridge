"""The look shared by the monitor and the plain commands: palette, Boo the
ghost, the title, and small Rich renderables (sparklines, bars, spectrogram).

Needs Rich only, so the plain commands can use it without the ``[cli]`` extra.
"""

from __future__ import annotations

import math
import re
from typing import Any

from rich.text import Text

# ── palette: principled-intelligence.com, navy to indigo, one mint accent ─────
# red only for what failed or is down; amber only for waiting or reconnecting
BG = "#0c1f3a"
SURFACE = "#0e2442"
PANEL = "#123057"
BORDER = "#273c5a"
INDIGO = "#1b2554"
DIM = "#6f7f96"
MUTED = "#98a4b4"
INK = "#e8eef5"
BRIGHT = "#ffffff"
ACCENT = "#72e3c9"
ACCENT_HI = "#7ff5d8"
ACCENT_DEEP = "#3fb39b"
ICE = "#dff2fe"
AMBER = "#f5b445"
RED = "#f26b6b"

# ── Boo: a 16x16, 4-tone pixel ghost, drawn with half blocks (16 x 8 cells) ───
# pixels: "." transparent, "1" ink (outline, eyes), "2" shade, "3" body, "4" accent
# ink is the monitor's own background, so the outline only shows on a light terminal
_TONES = {"1": BG, "4": "#4fd1b5", "2": "#a6e8da", "3": "#f4fbff"}

_HEAD = [
    ".....111111.....",
    "...1133333311...",
    "..133333333331..",
    ".13333333333331.",
    ".13333333333321.",
    "1333333333333321",
    "1333333333333321",
    "1333333333333321",
    "1333333333333321",
    "1333333333333321",
    "1333333333333321",
    "1333333333333221",
    "1333333333332221",
    "1333333333322221",
]

MOODS = ("idle", "blink", "happy", "worried", "down", "sleep")


def _hem(shift: int) -> list[str]:
    """Four lobes, 2 px wide and a whole cell tall; ``shift`` ripples them sideways."""
    row = []
    for c in range(16):
        inside = 1 <= c <= 14 and (c + shift) % 4 in (1, 2)
        row.append(("2" if c >= 12 else "3") if inside else ".")
    return ["".join(row)] * 2


def _face(mood: str) -> dict[tuple[int, int], str]:
    px: dict[tuple[int, int], str] = {}

    def put(r: int, c: int, rows: list[str]) -> None:
        for dr, line in enumerate(rows):
            for dc, ch in enumerate(line):
                if ch != " ":
                    px[(r + dr, c + dc)] = ch

    left, right = 4, 10  # left columns of the two eyes
    if mood == "idle":
        put(5, left, ["41", "11", "11"])
        put(5, right, ["41", "11", "11"])
        put(9, 7, ["11"])
    elif mood == "blink":
        put(7, left, ["11"])
        put(7, right, ["11"])
        put(9, 7, ["11"])
    elif mood == "happy":
        put(5, left - 1, [" 1 ", "1 1"])
        put(5, right, [" 1 ", "1 1"])
        put(8, 6, ["1  1"])
        put(9, 7, ["11"])
        put(8, 2, ["44"])
        put(8, 12, ["44"])
    elif mood == "worried":
        put(4, left + 1, ["1"])
        put(4, right, ["1"])
        put(5, left, ["11", "41", "11"])
        put(5, right, ["11", "41", "11"])
        put(9, 6, [" 11 ", "1  1"])
        put(2, 13, ["4"])
        put(3, 13, ["4"])
    elif mood == "down":
        put(5, left - 1, ["1 1", " 1 ", "1 1"])
        put(5, right, ["1 1", " 1 ", "1 1"])
        put(9, 6, ["1111"])
    elif mood == "sleep":
        put(7, left - 1, ["111"])
        put(7, right, ["111"])
        put(9, 7, ["4"])
    return px


def ghost_pixels(mood: str = "idle", step: int = 0) -> list[str]:
    """One 16x16 frame; ``step`` ripples the hem one pixel per step."""
    rows = [list(r) for r in _HEAD + _hem(step % 4)]
    for (r, c), ch in _face(mood).items():
        rows[r][c] = ch
    return ["".join(r) for r in rows]


_ASCII = {
    "idle": ["   .-----.   ", "  /       \\  ", " |  o   o  | ", " |    -    | ",
             " |         | ", " |         | ", " |         | ", " '^-^-^-^-^' "],
    "worried": ["   .-----.   ", "  /  ' '  \\  ", " |  O   O  | ", " |   /-\\   | ",
                " |         | ", " |         | ", " |         | ", " '^-^-^-^-^' "],
    "down": ["   .-----.   ", "  /       \\  ", " |  x   x  | ", " |   ---   | ",
             " |         | ", " |         | ", " |         | ", " '^-^-^-^-^' "],
}
_ASCII["happy"] = [r.replace("o   o", "^   ^") for r in _ASCII["idle"]]
_ASCII["blink"] = _ASCII["sleep"] = [r.replace("o   o", "-   -") for r in _ASCII["idle"]]


def visible(text: str) -> str:
    """Text from outside (bots, users, logs) with its control characters spelled
    out, so that it cannot send escape sequences to the terminal."""
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", lambda m: f"\\x{ord(m[0]):02x}", text)


def clean(value: Any, depth: int = 100) -> Any:
    """A copy of a decoded JSON value with every string, keys included, made
    ``visible``. For display only: replay and ``--json`` need the original."""
    if isinstance(value, str):
        return visible(value)
    if not isinstance(value, (dict, list)):
        return value
    if not depth:
        return "…"
    if isinstance(value, list):
        return [clean(item, depth - 1) for item in value]
    return {clean(key): clean(item, depth - 1) for key, item in value.items()}


def half_block(top: str, bottom: str, upper: bool = False) -> tuple[str, str]:
    """Two stacked pixels in one cell, as (glyph, style): the lower half is drawn
    on the colour of the upper one, or the other way round with ``upper``.

    In many fonts a half block stops a little short of the edge of its cell, and
    the background shows there as a thin line: pick the half whose background is
    not seen next to it."""
    if top == bottom:
        return "█", f"{top} on {top}"
    return ("▀", f"{top} on {bottom}") if upper else ("▄", f"{bottom} on {top}")


def ghost(mood: str = "idle", step: int = 0, mode: str = "color") -> Text:
    """Boo in a mood. mode: color (Rich maps it down to 256 or 16 colours),
    mono (NO_COLOR: body lit, outline and face as gaps) or ascii (no Unicode)."""
    if mode == "ascii":
        return Text("\n".join(_ASCII[mood]))
    pixels = ghost_pixels(mood, step)
    text = Text()
    for y in range(0, 16, 2):
        top, bottom = pixels[y], pixels[y + 1]
        for x in range(16):
            if mode == "mono":
                a, b = top[x] in "234", bottom[x] in "234"
                text.append({(True, True): "█", (True, False): "▀", (False, True): "▄"}.get((a, b), " "))
                continue
            fg, bg = _TONES.get(top[x]), _TONES.get(bottom[x])
            if fg and bg:
                glyph, style = half_block(fg, bg)
                text.append(glyph, style=style)
            elif fg:
                text.append("▀", style=fg)
            elif bg:
                text.append("▄", style=bg)
            else:
                text.append(" ")
        if y < 14:
            text.append("\n")
    return text


# ── the title: block-letter SPECTRAL, a small mint "bridge" under its right end
# pre-rendered (figlet ANSI Shadow and Future) so nothing is needed at runtime
_TITLE_TOP = ['███████╗██████╗ ███████╗ ██████╗████████╗██████╗  █████╗ ██╗', '██╔════╝██╔══██╗██╔════╝██╔════╝╚══██╔══╝██╔══██╗██╔══██╗██║', '███████╗██████╔╝█████╗  ██║        ██║   ██████╔╝███████║██║', '╚════██║██╔═══╝ ██╔══╝  ██║        ██║   ██╔══██╗██╔══██║██║', '███████║██║     ███████╗╚██████╗   ██║   ██║  ██║██║  ██║███████╗', '╚══════╝╚═╝     ╚══════╝ ╚═════╝   ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝']
_TITLE_ASCII = [' ____  ____  _____ ____ _____ ____      _    _', '/ ___||  _ \\| ____/ ___|_   _|  _ \\    / \\  | |', '\\___ \\| |_) |  _|| |     | | | |_) |  / _ \\ | |', ' ___) |  __/| |__| |___  | | |  _ <  / ___ \\| |___', '|____/|_|   |_____\\____| |_| |_| \\_\\/_/   \\_\\_____|']
_TITLE_BRIDGE = ["┏┓ ┏━┓╻╺┳┓┏━╸┏━╸", "┣┻┓┣┳┛┃ ┃┃┃╺┓┣╸ ", "┗━┛╹┗╸╹╺┻┛┗━┛┗━╸"]


def title(sub: str = "", mode: str = "color") -> Text:
    """The title; ``sub`` is written small to the left of "bridge"."""
    top = _TITLE_ASCII if mode == "ascii" else _TITLE_TOP
    width = max(map(len, top))
    color = mode == "color"
    text = Text()
    for line in top:
        for ch in line:
            text.append(ch, style=(f"bold {BRIGHT}" if ch == "█" else ACCENT_DEEP) if color else "bold")
        text.append("\n")
    if mode == "ascii":
        word = "b r i d g e"
        text.append(" " * max(0, width - len(word) - len(sub) - 2))
        text.append(f"{sub}  " if sub else "  ", style=MUTED if color else "")
        text.append(word, style="bold")
        return text
    for i, line in enumerate(_TITLE_BRIDGE):
        label = sub if i == 2 else ""
        text.append(f"{label:<{width - len(line)}}", style=MUTED if color else "")
        text.append(line, style=f"bold {ACCENT}" if color else "bold")
        if i < len(_TITLE_BRIDGE) - 1:
            text.append("\n")
    return text


def render_mode(console: Any) -> str:
    """The richest look the terminal can show: color, mono or ascii.

    Rich already maps truecolor down to 256 or 16 colours from COLORTERM and
    TERM, and turns colour off for NO_COLOR or a pipe."""
    encoding = (getattr(console, "encoding", "") or "").lower()
    if not encoding.startswith("utf"):
        return "ascii"
    if console.color_system is None or getattr(console, "no_color", False):
        return "mono"
    return "color"


# ── small renderables ─────────────────────────────────────────────────────────
_BLOCKS = " ▁▂▃▄▅▆▇█"


def sparkline(values: list[float], color: str = ACCENT, hi: float | None = None) -> Text:
    """One block per value, scaled to ``hi`` (the largest value by default)."""
    top = hi or max(values or [1]) or 1
    text = Text()
    for v in values:
        idx = 0 if v <= 0 else max(1, min(8, round(v / top * 8)))
        text.append(_BLOCKS[idx], style=color)
    return text


def bar(frac: float, width: int, color: str, bg: str = BORDER) -> Text:
    """A horizontal bar with eighth-block precision."""
    frac = max(0.0, min(1.0, frac))
    full = frac * width
    n = int(full)
    text = Text("█" * n, style=color)
    partial = " ▏▎▍▌▋▊▉"[int((full - n) * 8)] if n < width else " "
    if partial != " ":
        text.append(partial, style=f"{color} on {bg}")
        n += 1
    text.append(" " * (width - n), style=f"on {bg}")
    return text


# navy → indigo → teal → mint → ice → white
_RAMP = [
    (12, 31, 58), (27, 37, 84), (30, 78, 100), (63, 179, 155),
    (114, 227, 201), (166, 240, 222), (223, 242, 254), (255, 255, 255),
]


def ramp(x: float) -> str:
    x = max(0.0, min(1.0, x))
    pos = x * (len(_RAMP) - 1)
    i = int(pos)
    j = min(i + 1, len(_RAMP) - 1)
    f = pos - i
    r, g, b = (int(_RAMP[i][k] + (_RAMP[j][k] - _RAMP[i][k]) * f) for k in range(3))
    return f"rgb({r},{g},{b})"


_TICKS = ((10, "10ms"), (100, "100ms"), (1000, "1s"), (10_000, "10s"), (60_000, "1m"))


def spectrogram(
    points: list[tuple[float, float]],
    now: float,
    *,
    columns: int = 60,
    seconds_per_column: float = 10.0,
    rows: int = 8,
    lo_ms: float = 10.0,
    hi_ms: float = 120_000.0,
    label_width: int = 6,
) -> Text:
    """Time × log latency, colour = how many requests: each point is
    (finished_at, latency ms). Two latency bins per text row (half blocks)."""
    bins = rows * 2
    lo, hi = math.log(lo_ms), math.log(hi_ms)
    grid = [[0] * columns for _ in range(bins)]
    for finished_at, ms in points:
        x = columns - 1 - int((now - finished_at) // seconds_per_column)
        if not 0 <= x < columns:
            continue
        y = int((math.log(max(ms, lo_ms)) - lo) / (hi - lo) * bins)
        grid[max(0, min(bins - 1, y))][x] += 1
    peak = max((max(r) for r in grid), default=0) or 1
    labels = {}
    for ms, label in _TICKS:
        y = int((math.log(ms) - lo) / (hi - lo) * bins)
        labels[(bins - 1 - y) // 2] = label
    empty = "rgb(15,23,42)"
    text = Text()
    for line in range(rows):
        top_bin, bottom_bin = bins - 1 - 2 * line, bins - 2 - 2 * line
        label = labels.get(line, "")
        text.append(f"{label:>{label_width}} ", style=MUTED)
        text.append("┤" if label else "│", style=BORDER)
        for x in range(columns):
            a, b = grid[top_bin][x], grid[bottom_bin][x]
            fg = ramp(0.15 + 0.85 * math.log1p(a) / math.log1p(peak)) if a else empty
            bg = ramp(0.15 + 0.85 * math.log1p(b) / math.log1p(peak)) if b else empty
            glyph, style = half_block(fg, bg, upper=a > b)  # the empty one behind
            text.append(glyph, style=style)
        text.append("\n")
    text.append(" " * label_width + " └" + "─" * columns + "\n", style=BORDER)
    axis = [" "] * columns
    span_min = columns * seconds_per_column / 60
    for frac in (0.75, 0.5, 0.25):
        label = f"-{span_min * frac:.0f}m"
        pos = int(columns * (1 - frac))
        axis[pos : pos + len(label)] = label
    axis[columns - 3 :] = "now"
    text.append(" " * (label_width + 2) + "".join(axis), style=MUTED)
    return text
