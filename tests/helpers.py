import contextlib
import tempfile
from pathlib import Path


class HomeSwap:
    """A temp bonsai home per test; every config path re-rooted."""
    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        home = Path(self._tmp.name) / "home"
        home.mkdir(parents=True, exist_ok=True)
        import bonsai.config as config
        self._config = config
        self._old = config.HOME
        config.HOME = home
        self.path = home

    def cleanup(self):
        self._config.HOME = self._old
        self._tmp.cleanup()


@contextlib.contextmanager
def fake_c1_lane():
    """Create temporary C1 artifacts and point the lane at them.

    This lets tests exercise the C1-specific path on a clean clone without
    local model files. It also disables served-pin HTTP checks so the lane is
    deterministic offline.
    """
    from bonsai import c1
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name).resolve()
    base = root / "base.gguf"
    adapter = root / "adapter.gguf"
    grammar = root / "grammars" / "lazy.gbnf"
    grammar.parent.mkdir(parents=True, exist_ok=True)
    base.write_bytes(b"base-weights")
    adapter.write_bytes(b"adapter")
    grammar.write_text("root ::= \"ok\"\n", encoding="utf-8")
    try:
        with c1.served_pin(False), c1.model_path(base), \
                c1.adapter_path(adapter), c1.grammar_path(grammar):
            yield {"base": base, "adapter": adapter, "grammar": grammar}
    finally:
        tmp.cleanup()


def state_paths(config) -> tuple:
    """The suite helper, restated for the standalone: tests swap the
    single HOME; here it just returns the one key to swap."""
    return ("HOME",)


def swap_home(config):
    """Context-free swap used by the ported suites' setUp bodies."""
    home = Path(tempfile.mkdtemp()) / "home"
    home.mkdir(parents=True, exist_ok=True)
    config.HOME = home
    return home


class WSwapper:
    """Swaps the whole HOME (the standalone has exactly one config path)."""
    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        home = Path(self._tmp.name) / "home"
        home.mkdir(parents=True, exist_ok=True)
        import bonsai.config as config
        self._config = config
        self._old = config.HOME
        self._old_home = home
        config.HOME = Path(self._tmp.name) / "home_ws"
        self._config.HOME.mkdir(parents=True, exist_ok=True)

    def cleanup(self):
        self._config.HOME = self._old
        self._tmp.cleanup()
