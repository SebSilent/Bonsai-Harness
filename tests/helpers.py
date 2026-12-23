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


def state_paths(config) -> tuple:
    """The Tacit suite's helper, restated for the standalone: tests swap the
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
