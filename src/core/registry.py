"""Finds methods: every folder in src/methods/ that exposes VARIANTS = {name: factory}.

Adding a folder is enough; nothing else needs to change for scripts to see it.
"""
import importlib
import pkgutil

_found = None
_failed = {}     # method folders that could not be imported, with the error


def _discover():
    global _found
    if _found is None:
        import src.methods as pkg
        _found = {}
        for info in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda i: i.name):
            if not info.ispkg or info.name.startswith("_"):
                continue
            try:
                module = importlib.import_module(f"src.methods.{info.name}")
            except Exception as e:   # one broken folder must not take the others down
                import warnings
                warnings.warn(f"method folder {info.name!r} skipped: {type(e).__name__}: {e}")
                _failed[info.name] = e
                continue
            for name, factory in getattr(module, "VARIANTS", {}).items():
                if name in _found:
                    raise ValueError(f"method name {name!r} is defined twice")
                _found[name] = (factory, info.name)
    return _found


def names():
    return list(_discover())


def folder(name):
    return _discover()[name][1]


def get(name, **overrides):
    """A fresh, unfitted instance of method `name`."""
    try:
        factory, _ = _discover()[name]
    except KeyError:
        hint = f" (folders that failed to import: {_failed})" if _failed else ""
        raise KeyError(f"unknown method {name!r}; available: {', '.join(names())}{hint}") from None
    m = factory(**overrides)
    m.name = name
    return m


# ---------------------------------------------------------------- factor miners (src/miners/)
_miners = None


def _discover_miners():
    global _miners
    if _miners is None:
        import src.miners as pkg
        _miners = {}
        for info in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda i: i.name):
            if not info.ispkg or info.name.startswith("_"):
                continue
            try:
                module = importlib.import_module(f"src.miners.{info.name}")
            except Exception as e:
                import warnings
                warnings.warn(f"miner folder {info.name!r} skipped: {type(e).__name__}: {e}")
                continue
            for name, factory in getattr(module, "MINERS", {}).items():
                if name in _miners:
                    raise ValueError(f"miner name {name!r} is defined twice")
                _miners[name] = factory
    return _miners


def miner_names():
    return list(_discover_miners())


def get_miner(name, **overrides):
    try:
        factory = _discover_miners()[name]
    except KeyError:
        raise KeyError(f"unknown miner {name!r}; available: {', '.join(miner_names())}") from None
    m = factory(**overrides)
    m.name = name
    return m
