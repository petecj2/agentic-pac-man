"""Spawn and tear down the MAME subprocess.

MAME is started *after* the bridge server is listening, and its stdout/stderr go
to a log file rather than the terminal - MAME is chatty and its warnings would
otherwise bury the handshake output.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import TracebackType

from ..config import BRIDGE_LUA, BridgeConfig
from ..game.memory_map import watch_addresses


class MameNotFound(Exception):
    """No MAME binary. Carries install instructions for the current platform."""


class RomNotFound(Exception):
    """The Pac-Man ROM is missing. Not something this project can supply."""


INSTALL_HINT = """MAME is not installed, and this machine has no package manager to install it with.

The practical route on Apple Silicon is Homebrew, whose installer needs your
password, so it has to be you who runs it:

    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    brew install mame

Building MAME from source is the alternative, but it needs SDL2 plus a
multi-hour compile, so it is only worth it if you would rather not add Homebrew.

If MAME is already somewhere unusual, point at it instead:

    export MAME_BIN=/path/to/mame
"""


def check_prerequisites(cfg: BridgeConfig) -> None:
    """Fail early, with something actionable, rather than mid-handshake."""
    if cfg.mame_bin is None:
        raise MameNotFound(INSTALL_HINT)
    if not cfg.rom_zip_path.is_file():
        raise RomNotFound(
            f"{cfg.rom_zip_path} not found.\n\n"
            "Pac-Man's ROM is copyrighted and is not distributed with this project.\n"
            f"Place your own pacman.zip at {cfg.rom_zip_path}.\n"
            "MAME is strict about contents: verify with\n"
            f"    {cfg.mame_bin} -rompath {cfg.rom_dir} -verifyroms {cfg.rom}"
        )


def build_argv(cfg: BridgeConfig, run_dir: Path) -> list[str]:
    """Assemble the MAME command line.

    nvram/cfg/diff directories are redirected into the run directory so high
    scores and control remapping cannot leak between runs - an episode has to
    start from the same machine state every time to be reproducible.
    """
    assert cfg.mame_bin is not None, "call check_prerequisites() first"
    argv = [
        str(cfg.mame_bin),
        cfg.rom,
        "-rompath", str(cfg.rom_dir),
        "-autoboot_script", str(BRIDGE_LUA),
        "-autoboot_delay", "1",
        "-nvram_directory", str(run_dir / "nvram"),
        "-cfg_directory", str(run_dir / "cfg"),
        "-diff_directory", str(run_dir / "diff"),
        # Skip the "type OK to continue" nag about imperfect emulation.
        "-skip_gameinfo",
    ]
    # speed <= 0 means "as fast as the host can manage", for batch evaluation.
    # Throttling to a multiple of realtime is what makes a game take ten seconds
    # of wall clock; unthrottled it is bounded by the bridge round trip instead.
    argv += ["-nothrottle"] if cfg.speed <= 0 else ["-speed", f"{cfg.speed:g}"]
    argv += ["-window", "-nomaximize"] if cfg.window else ["-video", "none"]
    if not cfg.sound:
        argv += ["-sound", "none"]
    return argv


def bridge_env(cfg: BridgeConfig) -> dict[str, str]:
    """Environment for bridge.lua.

    ``-autoboot_script`` takes no arguments, so configuration reaches the Lua
    side through the environment. These names are read by mame/bridge.lua.
    """
    # The watch list is derived from memory_map.py rather than duplicated in the
    # Lua script, so a corrected address only has to change in one place.
    watch = ",".join(f"{name}:{addr:x}" for name, addr in watch_addresses().items())
    return os.environ | {
        "PACMAN_BRIDGE_HOST": cfg.host,
        "PACMAN_BRIDGE_PORT": str(cfg.port),
        "PACMAN_BRIDGE_MECHANISM": cfg.mechanism,
        "PACMAN_BRIDGE_FRAME_SKIP": str(cfg.frame_skip),
        "PACMAN_BRIDGE_WATCH": watch,
    }


class MameProcess:
    """A running MAME, torn down on context exit."""

    def __init__(self, cfg: BridgeConfig, run_dir: Path) -> None:
        self.cfg = cfg
        self.run_dir = run_dir
        self.argv = build_argv(cfg, run_dir)
        self.log_path = run_dir / "mame.log"
        self._proc: subprocess.Popen[bytes] | None = None
        self._log = None

    def start(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("wb")
        self._proc = subprocess.Popen(
            self.argv,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=bridge_env(self.cfg),
            cwd=str(self.run_dir),
        )

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc else None

    def poll(self) -> int | None:
        """Exit code if MAME has died, else None."""
        return self._proc.poll() if self._proc else None

    def tail_log(self, lines: int = 25) -> str:
        """Last few lines of MAME's output, for error reporting."""
        if not self.log_path.is_file():
            return "(no MAME log)"
        text = self.log_path.read_text(errors="replace").splitlines()
        return "\n".join(text[-lines:]) or "(MAME log is empty)"

    def stop(self, timeout: float = 5.0) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout)
        if self._log is not None:
            self._log.close()
            self._log = None

    def __enter__(self) -> "MameProcess":
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()
