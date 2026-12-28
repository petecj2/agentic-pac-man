"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def _placeholder_api_key(monkeypatch):
    """Jev's agents refuse to be built without OPENROUTER_API_KEY, even for tests that
    use a stub client and never touch the network. Supply a placeholder when none is
    set, so a fresh clone's suite passes without credentials. Tests that check the
    missing-key error delete it themselves."""
    import os
    if not os.environ.get("OPENROUTER_API_KEY"):
        monkeypatch.setenv("OPENROUTER_API_KEY", "placeholder-for-tests")
