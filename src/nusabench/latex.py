"""Pure-ASCII LaTeX escaping, macro generation, and tabularx rendering helpers."""

from __future__ import annotations

import re

_LATEX_SPECIAL_RE = re.compile(r"([\\{}#$%&_^~])")
_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "#": r"\#",
    "$": r"\$",
    "%": r"\%",
    "&": r"\&",
    "_": r"\_",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
}


def assert_pure_ascii(text: str, label: str = "output") -> str:
    """Verify `text` contains only 7-bit ASCII characters."""
    bad = [(idx, ch) for idx, ch in enumerate(text) if ord(ch) >= 128]
    if bad:
        raise ValueError(f"Non-ASCII character in {label}: {bad[:5]}")
    return text


def escape_latex(text: str) -> str:
    """Escape LaTeX special characters and normalize common Unicode symbols to ASCII."""
    normalized = (
        str(text)
        .replace("\u2192", "->")
        .replace("\u00d7", "x")
        .replace("\u2265", ">=")
        .replace("\u2264", "<=")
        .replace("\u2014", "---")
        .replace("\u2013", "--")
        .replace("\u00b7", "*")
    )
    escaped = _LATEX_SPECIAL_RE.sub(lambda m: _LATEX_ESCAPES[m.group(1)], normalized)
    return assert_pure_ascii(escaped, "escape_latex")


def format_pct(value: float | None, digits: int = 2, latex: bool = True) -> str:
    """Format a 0..1 ratio as a percentage string (`--` when None)."""
    if value is None:
        return "--"
    suffix = r"\%" if latex else "%"
    return f"{value * 100:.{digits}f}{suffix}"


def format_pp(delta: float | None, digits: int = 2) -> str:
    """Format a 0..1 ratio delta as signed percentage points."""
    if delta is None:
        return "--"
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta * 100:.{digits}f} pp"


def make_macro(name: str, value: str) -> str:
    """Render a safe LaTeX `\\newcommand` macro line."""
    clean_name = re.sub(r"[^A-Za-z]", "", name)
    if not clean_name:
        raise ValueError(f"Invalid LaTeX macro name: {name!r}")
    return f"\\newcommand{{\\{clean_name}}}{{{assert_pure_ascii(value, clean_name)}}}"
