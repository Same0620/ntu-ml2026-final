"""List every method the scripts can use (found automatically in src/methods/).

Usage:
    python scripts/list_methods.py
"""
import _setup  # noqa: F401

import inspect
import sys

from src.core import registry


def main():
    print(f"{'method':12s} {'folder':12s} {'target':7s} {'rule':13s} description")
    for name in registry.names():
        m = registry.get(name)
        doc = (inspect.getdoc(sys.modules[type(m).__module__]) or "").splitlines()
        print(f"{name:12s} {registry.folder(name):12s} {m.target:7s} {m.rule:13s} {doc[0] if doc else ''}")


if __name__ == "__main__":
    main()
