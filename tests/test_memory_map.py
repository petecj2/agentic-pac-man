"""The step-4 memory map and its decoders. Pure logic, no emulator."""

from __future__ import annotations

from agentic_pac_man.game import memory_map as mm


def test_every_entry_records_its_status():
    for spec in mm.ALL:
        assert spec.status in ("verified", "chosen", "unidentified"), spec
        assert spec.evidence, f"{spec.name} has no evidence recorded"


def test_chosen_entries_list_their_alternatives():
    """`chosen` means rivals existed; without alternatives it should be `verified`."""
    for spec in mm.ALL:
        if spec.status == "chosen":
            assert spec.alternatives, f"{spec.name} is 'chosen' but lists no rivals"
            assert spec.reason, f"{spec.name} is 'chosen' but records no reason"
        if spec.status == "verified":
            assert not spec.alternatives, f"{spec.name} is 'verified' but has rivals"


def test_position_pair_is_adjacent_and_ordered_y_then_x():
    """Pac-Man stores the pair Y then X; downstream tile maths relies on it."""
    assert mm.PAC_X.addr == mm.PAC_Y.addr + 1


def test_addresses_are_inside_the_sampled_window():
    for spec in mm.ALL:
        assert mm.WRAM_LO <= spec.addr <= mm.WRAM_HI, spec
        assert spec.addr + spec.size - 1 <= mm.WRAM_HI, spec


def test_score_decodes_little_endian_bcd():
    # 0570 = low byte 0x70, mid 0x05, high 0x00
    raw = {0x4E80: 0x70, 0x4E81: 0x05, 0x4E82: 0x00}
    assert mm.score(raw) == 570


def test_score_decodes_a_six_digit_value():
    raw = {0x4E80: 0x34, 0x4E81: 0x12, 0x4E82: 0x09}
    assert mm.score(raw) == 91234


def test_score_rejects_non_bcd_rather_than_mangling_it():
    """Boot and attract leave junk in these bytes; a wrong number would be worse."""
    assert mm.score({0x4E80: 0xFF, 0x4E81: 0x00, 0x4E82: 0x00}) is None
    assert mm.score({0x4E80: 0x0A, 0x4E81: 0x00, 0x4E82: 0x00}) is None
    assert mm.score({0x4E80: 0xA0, 0x4E81: 0x00, 0x4E82: 0x00}) is None


def test_score_is_none_when_bytes_are_missing():
    assert mm.score({0x4E80: 0x00}) is None
    assert mm.score({}) is None


def test_lives_accepts_plausible_counts():
    assert mm.lives({0x4E00: 3}) == 3
    assert mm.lives({0x4E00: 0}) == 0


def test_lives_rejects_boot_junk():
    """96 was a real reading from the power-on self-test pattern."""
    assert mm.lives({0x4E00: 96}) is None
    assert mm.lives({0x4E00: 6}) is None
    assert mm.lives({}) is None


def test_position_returns_x_then_y():
    raw = {mm.PAC_X.addr: 112, mm.PAC_Y.addr: 128}
    assert mm.position(raw) == (112, 128)


def test_position_is_none_when_incomplete():
    assert mm.position({mm.PAC_X.addr: 1}) is None
    assert mm.position({}) is None


def test_watch_addresses_expands_multibyte_entries():
    watch = mm.watch_addresses()
    assert watch["score0"] == 0x4E80
    assert watch["score1"] == 0x4E81
    assert watch["score2"] == 0x4E82
    assert watch["lives"] == mm.LIVES.addr
    assert watch["pac_x"] == mm.PAC_X.addr
    assert watch["pac_y"] == mm.PAC_Y.addr


def test_watch_addresses_round_trip_through_decoders():
    """What bridge.lua reports by name must decode via the by-address decoders.

    This is the contract between the Lua watch list and memory_map; breaking it
    would silently produce `None` scores rather than an error.
    """
    watch = mm.watch_addresses()
    packet = {"score0": 0x70, "score1": 0x05, "score2": 0x00, "lives": 2,
              "pac_x": 100, "pac_y": 120}
    by_addr = {addr: packet[name] for name, addr in watch.items() if name in packet}
    assert mm.score(by_addr) == 570
    assert mm.lives(by_addr) == 2
    assert mm.position(by_addr) == (100, 120)


def test_unidentified_fields_are_documented():
    """Dots and mode are absent on purpose; the reason must be written down."""
    assert "video RAM" in mm.DOTS_NOTE
    assert "47" in mm.DOTS_NOTE  # the score-implied count that rejected the rivals
    assert mm.MODE_NOTE.strip()
