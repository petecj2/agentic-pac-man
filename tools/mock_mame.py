#!/usr/bin/env python3
"""Standalone entry point for the mock bridge client.

The implementation lives in the package (agentic_pac_man.mame.mock) because the
CLI and the tests both import it; this is just a convenient way to point one at
an already-running server:

    python tools/mock_mame.py --port 8900
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_pac_man.mame.mock import MockMame  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8900)
    args = parser.parse_args()

    mock = MockMame(args.host, args.port)
    mock.connect()
    try:
        mock.run()
    finally:
        mock.close()
