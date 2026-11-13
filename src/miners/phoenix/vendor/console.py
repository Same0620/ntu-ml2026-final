"""Small, thread-safe console helpers (vendored from ultra_foundry phoenix_tpe_gp/console.py)."""

from __future__ import annotations

from threading import Lock


_PRINT_LOCK = Lock()


def elapsed_text(seconds: float) -> str:
    value = max(0.0, float(seconds))
    if value < 10:
        return f"{value:.2f}s"
    if value < 60:
        return f"{value:.1f}s"
    minutes, remainder = divmod(value, 60)
    return f"{int(minutes)}m{remainder:04.1f}s"


VERBOSE = True     # port: the miner can silence progress lines


def phoenix_log(section: str, message: str) -> None:
    """Write one complete Phoenix progress line without thread interleaving."""
    if not VERBOSE:
        return
    with _PRINT_LOCK:
        print(f"[PHOENIX-{section}] {message}", flush=True)
