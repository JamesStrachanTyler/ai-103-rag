"""Lightweight step logger for `--verbose` learning mode.

Prints labeled pipeline stages so you can follow data through ingest/ask
without a debugger. All output goes to stderr and is flushed immediately so
slow steps (e.g. opening Chroma on a network drive) still show progress.

Uses ANSI colours when stderr is a TTY (respects ``NO_COLOR``).
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any


class _Palette:
    reset = "\033[0m"
    bold = "\033[1m"
    dim = "\033[2m"
    cyan = "\033[36m"
    green = "\033[32m"
    yellow = "\033[33m"
    magenta = "\033[35m"
    blue = "\033[34m"
    red = "\033[31m"
    white = "\033[37m"

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def paint(self, text: str, *styles: str) -> str:
        if not self.enabled or not styles:
            return text
        return f"{''.join(styles)}{text}{self.reset}"


def colours_enabled(stream: Any = None) -> bool:
    stream = stream or sys.stderr
    if os.getenv("NO_COLOR"):
        return False
    if os.getenv("FORCE_COLOR"):
        return True
    return hasattr(stream, "isatty") and stream.isatty()


# Shared palette for CLI startup lines (same rules as VerboseLogger).
CLI = _Palette(colours_enabled())


class VerboseLogger:
    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self._step = 0
        self._phase_started: float | None = None
        self.c = _Palette(enabled and colours_enabled())

    def _write(self, message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    def banner(self, message: str) -> None:
        if not self.enabled:
            return
        self._write(self.c.paint(f"\n{message}", self.c.bold, self.c.cyan))

    def startup(self, message: str) -> None:
        """Immediate progress line during init (before numbered steps)."""
        if not self.enabled:
            return
        now = time.perf_counter()
        if self._phase_started is None:
            self._phase_started = now
            elapsed = 0.0
        else:
            elapsed = now - self._phase_started
        stamp = self.c.paint(f"[{elapsed:6.1f}s]", self.c.dim, self.c.cyan)
        body = self.c.paint(message, self.c.cyan)
        self._write(f"  {stamp} {body}")

    def step(self, title: str) -> None:
        if not self.enabled:
            return
        self._step += 1
        header = f"--- Step {self._step}: {title} ---"
        self._write("\n" + self.c.paint(header, self.c.bold, self.c.magenta))

    def info(self, message: str) -> None:
        if not self.enabled:
            return
        self._write(f"  {message}")

    def kv(self, **fields: Any) -> None:
        if not self.enabled:
            return
        for key, value in fields.items():
            key_s = self.c.paint(str(key), self.c.green)
            val_s = self.c.paint(str(value), self.c.white)
            self._write(f"  {key_s}: {val_s}")

    def preview(self, label: str, text: str, *, limit: int = 160) -> None:
        if not self.enabled:
            return
        cleaned = " ".join(text.split())
        if len(cleaned) > limit:
            cleaned = cleaned[: limit - 3] + "..."
        label_s = self.c.paint(label, self.c.blue)
        text_s = self.c.paint(cleaned, self.c.dim)
        self._write(f"  {label_s}: {text_s}")
