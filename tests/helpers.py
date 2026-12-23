import tempfile
from pathlib import Path


class HomeSwap:
    """A temp bonsai home per test (paths revert on cleanup)."""
    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        home = Path(self._tmp.name) / "home"
        home.mkdir(parents=True, exist_ok=True)
        import bonsai.config as config
        self._config = config
        self._old = config.HOME
        config.HOME = home

    def cleanup(self):
        self._config.HOME = self._old
        self._tmp.cleanup()
