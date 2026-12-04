#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

"""Unit tests for export_model_ota_context."""

import json
import struct
from collections.abc import Iterable
from pathlib import Path
from unittest.mock import patch

import export_model_ota_context
import pytest
from model_contract import MODEL_IMAGE_FORMAT_VERSION, symbol_name_hash

ELF = Path("zephyr.elf")
BINDINGS = {
    "sym_a": 0x20000000,
    "sym_b": 0x20000004,
    "sym_c": 0x1001,
}


def _firmware(rows: Iterable[tuple[str, int]], count: int | None = None):
    """Patch read_symbol_bytes_batch to serve rows as the binding table, with count entries."""
    rows = list(rows)
    count = len(rows) if count is None else count
    symbols = {
        export_model_ota_context.BINDING_TABLE_SYMBOL: b"".join(
            struct.pack("<II", symbol_name_hash(symbol), address) for symbol, address in rows
        ),
        export_model_ota_context.BINDING_COUNT_SYMBOL: struct.pack("<I", count),
    }
    return patch.object(export_model_ota_context, "read_symbol_bytes_batch", return_value=symbols)


def _slot(target: str, keep_symbols: list[str] | None = None) -> dict:
    slot = {"target": target, "flavor": "direct_axon", "contract_hash": 1}
    if keep_symbols is not None:
        slot["keep_symbols"] = keep_symbols
    return slot


class TestReadBindingTable:
    """read_binding_table on a patched binding table."""

    def test_maps_symbols_to_addresses_sorted(self) -> None:
        with _firmware(reversed(BINDINGS.items())):
            bindings = export_model_ota_context.read_binding_table(ELF, sorted(BINDINGS))

        assert bindings == BINDINGS

    def test_rejects_table_size_disagreeing_with_count(self) -> None:
        with (
            _firmware(BINDINGS.items(), count=4),
            pytest.raises(ValueError, match="expected 4 entries"),
        ):
            export_model_ota_context.read_binding_table(ELF, sorted(BINDINGS))

    def test_rejects_count_disagreeing_with_keep_symbols(self) -> None:
        with (
            _firmware(BINDINGS.items()),
            pytest.raises(ValueError, match="has 3 entries, slot contexts list 2"),
        ):
            export_model_ota_context.read_binding_table(ELF, ["sym_a", "sym_b"])

    def test_rejects_unknown_hash(self) -> None:
        with (
            _firmware(BINDINGS.items()),
            pytest.raises(ValueError, match="not in keep symbols"),
        ):
            export_model_ota_context.read_binding_table(ELF, ["sym_a", "sym_b", "sym_x"])

    def test_rejects_duplicate_rows(self) -> None:
        """A repeated row leaves another keep symbol unbound although every count agrees."""
        with (
            _firmware([("sym_a", 0x20000000)] * 3),
            pytest.raises(ValueError, match="binds only 1 of 3 symbols"),
        ):
            export_model_ota_context.read_binding_table(ELF, sorted(BINDINGS))

    def test_rejects_malformed_count(self) -> None:
        symbols = {
            export_model_ota_context.BINDING_COUNT_SYMBOL: b"\0\0",
            export_model_ota_context.BINDING_TABLE_SYMBOL: b"",
        }
        with (
            patch.object(export_model_ota_context, "read_symbol_bytes_batch", return_value=symbols),
            pytest.raises(ValueError, match="is 2 B, expected 4"),
        ):
            export_model_ota_context.read_binding_table(ELF, [])


class TestBuildContext:
    """build_context and how it combines the slot contexts."""

    def test_merges_keep_symbols_into_bindings(self) -> None:
        slots = [_slot("a", ["sym_a", "sym_c"]), _slot("b", ["sym_a", "sym_b"])]

        with patch.object(
            export_model_ota_context, "read_binding_table", return_value={"sym": 1}
        ) as read_binding_table:
            context = export_model_ota_context.build_context(slots, ELF, 1024, 0)

        read_binding_table.assert_called_once_with(ELF, ["sym_a", "sym_b", "sym_c"])
        assert context == {
            "format_version": MODEL_IMAGE_FORMAT_VERSION,
            "interlayer_buffer_size": 1024,
            "psum_buffer_size": 0,
            export_model_ota_context.CONTEXT_BINDINGS_KEY: {"sym": 1},
            "slots": slots,
        }

    def test_omits_what_is_not_given(self) -> None:
        """Without keep symbols the ELF is not read, so it need not exist."""
        context = export_model_ota_context.build_context([_slot("a")], ELF, None, None)

        assert context == {"format_version": MODEL_IMAGE_FORMAT_VERSION, "slots": [_slot("a")]}


class TestMain:
    """The command line on tmp_path files."""

    @staticmethod
    def _slot_context(tmp_path: Path, slot: dict) -> str:
        path = tmp_path / f"{slot['target']}.json"
        path.write_text(json.dumps(slot), encoding="utf-8")
        return str(path)

    def test_writes_context(self, tmp_path: Path) -> None:
        slot_b = _slot("b", ["sym_b", "sym_c"])
        slot_a = _slot("a", ["sym_a"])
        output = tmp_path / "out" / "context.json"
        argv = [
            "--slot-context", self._slot_context(tmp_path, slot_b),
            "--slot-context", self._slot_context(tmp_path, slot_a),
            "--elf", str(tmp_path / "zephyr.elf"),
            "--interlayer-buffer-size", "1024",
            "--psum-buffer-size", "0",
            "--output", str(output),
        ]  # fmt: skip

        with _firmware(BINDINGS.items()):
            result = export_model_ota_context.main(argv)

        assert result == 0
        assert json.loads(output.read_text(encoding="utf-8")) == {
            "format_version": MODEL_IMAGE_FORMAT_VERSION,
            "interlayer_buffer_size": 1024,
            "psum_buffer_size": 0,
            export_model_ota_context.CONTEXT_BINDINGS_KEY: BINDINGS,
            "slots": [slot_b, slot_a],
        }

    def test_missing_elf_exits_with_usage_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        output = tmp_path / "context.json"
        argv = [
            "--slot-context", self._slot_context(tmp_path, _slot("a", ["sym_a"])),
            "--elf", str(tmp_path / "zephyr.elf"),
            "--output", str(output),
        ]  # fmt: skip

        with pytest.raises(SystemExit) as excinfo:
            export_model_ota_context.main(argv)

        assert excinfo.value.code == 2
        assert "zephyr.elf" in capsys.readouterr().err
        assert not output.exists()
