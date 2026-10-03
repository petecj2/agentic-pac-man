"""Resolved paths and run configuration.

Deliberately stdlib-only. Steps 1-3 of the build order need to be runnable
before any third-party dependency is installed, so that a failure during bridge
validation is unambiguously a bridge failure.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAME_DIR = PROJECT_ROOT / "mame"
ROM_DIR = MAME_DIR / "roms"
BRIDGE_LUA = MAME_DIR / "bridge.lua"
RUNS_DIR = PROJECT_ROOT / "runs"

#: Where a Homebrew or MacPorts MAME lands. Checked after $MAME_BIN and $PATH.
MAME_CANDIDATES = (
    "/opt/homebrew/bin/mame",
    "/usr/local/bin/mame",
    "/opt/local/bin/mame",
)

#: MAME sets that are genuine Namco/Midway Pac-Man hardware (pacman/pacman.cpp),
#: in preference order. All of them share the memory map and maze this project
#: assumes, so any is fine. `puckman` is the Namco original; `pacman` is the
#: Midway release. Pac-Man-*themed* sets on other hardware are not interchangeable
#: - see DESIGN.md section 10.
ROM_SETS = ("pacman", "puckman")

#: Ways bridge.lua can wait for a decision. See BridgeConfig.mechanism.
MECHANISMS = ("block", "pause", "realtime")

#: Fallback when no ROM is present, so error messages can name something.
ROM_NAME = ROM_SETS[0]


def find_rom(rom_dir: Path = ROM_DIR) -> str | None:
    """Return the first supported Pac-Man set present in ``rom_dir``."""
    for name in ROM_SETS:
        if (rom_dir / f"{name}.zip").is_file():
            return name
    return None


#: Read once at import. Keeps an API key out of the shell history and out of the
#: command line, where it would land in a transcript. Never overrides an existing
#: variable, so an explicit export still wins, and never logs what it loaded.
_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def load_env_file(path: Path = _ENV_FILE) -> list[str]:
    """Load KEY=VALUE lines from ``.env``. Returns the names set, never the values."""
    if not path.is_file():
        return []
    loaded = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


load_env_file()


def find_mame() -> Path | None:
    """Locate a MAME binary, or None if there isn't one."""
    override = os.environ.get("MAME_BIN")
    if override:
        candidate = Path(override).expanduser()
        return candidate if candidate.is_file() else None

    on_path = shutil.which("mame")
    if on_path:
        return Path(on_path)

    for candidate in MAME_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            return path
    return None


@dataclass(slots=True)
class BridgeConfig:
    """Everything the MAME subprocess and the socket server need to agree on."""

    host: str = "127.0.0.1"
    port: int = 8900

    #: Exchange a state/action pair every Nth emulated frame. 1 means every
    #: frame; the right value is unknown until the handshake is measured.
    frame_skip: int = 1

    #: How bridge.lua waits for a decision. All three freeze or advance
    #: emulation deliberately; see DESIGN 4.3.
    #:   "block"    - never yield while waiting. Emulation is frozen because MAME
    #:                is single-threaded and the script is not yielding. Correct
    #:                and simplest; the window stops redrawing on long waits.
    #:   "pause"    - as "block", but after 100 ms also pause and yield so the
    #:                window stays live. For slow Phase 2 inference.
    #:   "realtime" - yield while waiting, so emulation keeps running and the
    #:                game does not wait for the agent. Real-time play.
    #:
    #: **"realtime" is the default, deliberately.** The other two freeze emulation
    #: while the agent decides, which measures a policy with latency factored out.
    #: That flatters a slow agent: it can take a second to answer and the ghosts
    #: wait for it. Real play does not work that way, so the ladder runs in real
    #: time and a slow decision arrives late - Pac-Man coasts past the junction it
    #: was deciding about, and the ghosts keep coming. See AGENT-LADDER.md section
    #: 9.2. Lockstep stays available for debugging, where a frozen frame is the
    #: point.
    mechanism: str = "realtime"

    #: Seconds to wait for bridge.lua to call home before giving up.
    connect_timeout: float = 30.0
    #: Seconds to wait for a single state packet before declaring a desync.
    step_timeout: float = 30.0

    # --- MAME process ---
    mame_bin: Path | None = None
    #: None auto-detects whichever supported set is present in ``rom_dir``.
    rom: str | None = None
    rom_dir: Path = ROM_DIR
    window: bool = True
    sound: bool = False
    #: Emulation speed as a multiple of realtime. **0 or less means unthrottled.**
    #:
    #: Keep this at 1.0 whenever ``mechanism`` is "realtime". Unthrottled emulation
    #: reaches ~1,285 fps here, so a 50 ms decision would cost 64 emulated frames
    #: instead of 3 - a latency penalty twenty times harsher than real play, and one
    #: that varies with host load, which makes it unreproducible. Unthrottled only
    #: makes sense in lockstep, where emulated time does not pass while the agent
    #: thinks at all.
    speed: float = 1.0

    def __post_init__(self) -> None:
        if self.mame_bin is None:
            self.mame_bin = find_mame()
        if self.rom is None:
            self.rom = find_rom(self.rom_dir) or ROM_NAME
        if self.mechanism not in MECHANISMS:
            raise ValueError(
                f"mechanism must be one of {', '.join(MECHANISMS)}, got {self.mechanism!r}"
            )
        if self.frame_skip < 1:
            raise ValueError(f"frame_skip must be >= 1, got {self.frame_skip}")

    @property
    def rom_zip_path(self) -> Path:
        """Where MAME will look for this set's zip.

        Derived from ``rom`` rather than pinned, so that pointing ``--rom`` at
        another set for a bridge-only smoke test checks for the right file.
        """
        return self.rom_dir / f"{self.rom}.zip"

    @property
    def is_pacman_hardware(self) -> bool:
        """Whether RAM addresses and input bindings are expected to mean anything."""
        return self.rom in ROM_SETS
