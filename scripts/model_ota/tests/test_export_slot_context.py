#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

"""Unit tests for export_slot_context."""

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import export_slot_context
import pytest

CONTRACT_HASH = 0xF4743AD3
METADATA = {
    "keep_symbols": ["demo_input_vector_list", "nrf_axon_interlayer_buffer"],
    "persistent_vars_cap": 8,
    "packed_output_bytes": 20,
    "input_vector_cnt": 2,
}


def _model_metadata(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "model_metadata.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _args(tmp_path: Path, *extra: str, flavor: str = "direct_axon") -> list[str]:
    return [
        "--slot-obj", str(tmp_path / "slot.obj"),
        "--target", "demo",
        "--flavor", flavor,
        "--partition-nodelabel", "model_demo_storage",
        "--partition-addr", "1417216",
        "--partition-size", "131072",
        "--model-image-offset", "32",
        "--output", str(tmp_path / "context_slot.json"),
        *extra,
    ]  # fmt: skip


class TestReadContractHash:
    """read_contract_hash on patched symbol bytes."""

    def test_reads_little_endian_word(self) -> None:
        data = CONTRACT_HASH.to_bytes(4, "little")

        with patch.object(export_slot_context, "read_symbol_bytes", return_value=data):
            contract_hash = export_slot_context.read_contract_hash(Path("slot.obj"))

        assert contract_hash == CONTRACT_HASH

    def test_rejects_wrong_size(self) -> None:
        with (
            patch.object(export_slot_context, "read_symbol_bytes", return_value=b"\0\0"),
            pytest.raises(ValueError, match="is 2 B, expected 4"),
        ):
            export_slot_context.read_contract_hash(Path("slot.obj"))


class TestLoadAxonKeep:
    """load_model_metadata and the fields copied from the model metadata."""

    def test_copies_keep_fields_only(self, tmp_path: Path) -> None:
        model_metadata = _model_metadata(tmp_path, {"target": "demo", **METADATA})

        fields = export_slot_context.load_model_metadata(model_metadata)

        assert fields == METADATA

    @pytest.mark.parametrize("field", export_slot_context.MODEL_METADATA_FIELDS)
    def test_rejects_missing_field(self, tmp_path: Path, field: str) -> None:
        metadata = {key: value for key, value in METADATA.items() if key != field}
        model_metadata = _model_metadata(tmp_path, metadata)

        with pytest.raises(ValueError, match=f"missing {field}"):
            export_slot_context.load_model_metadata(model_metadata)


class TestMain:
    """The command line on tmp_path files, with read_contract_hash patched."""

    @pytest.fixture(autouse=True)
    def patch_contract_hash(self) -> Iterator[None]:
        with patch.object(export_slot_context, "read_contract_hash", return_value=CONTRACT_HASH):
            yield

    def test_writes_slot_context(self, tmp_path: Path) -> None:
        model_metadata = _model_metadata(tmp_path, {"target": "demo", **METADATA})

        result = export_slot_context.main(_args(tmp_path, "--model-metadata", str(model_metadata)))

        assert result == 0
        assert json.loads((tmp_path / "context_slot.json").read_text(encoding="utf-8")) == {
            "target": "demo",
            "flavor": "direct_axon",
            "partition_nodelabel": "model_demo_storage",
            "partition_addr": 1417216,
            "partition_size": 131072,
            "model_image_offset": 32,
            "contract_hash": CONTRACT_HASH,
            **METADATA,
        }

    def test_axon_requires_model_metadata(self, tmp_path: Path) -> None:
        args = _args(tmp_path)

        with pytest.raises(SystemExit) as excinfo:
            export_slot_context.main(args)

        assert excinfo.value.code == 2
        assert not (tmp_path / "context_slot.json").exists()

    def test_rejects_unknown_flavor(self, tmp_path: Path) -> None:
        args = _args(tmp_path, flavor="neuton")

        with pytest.raises(SystemExit) as excinfo:
            export_slot_context.main(args)

        assert excinfo.value.code == 2
        assert not (tmp_path / "context_slot.json").exists()

    def test_bad_model_metadata_exits_with_usage_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        model_metadata = _model_metadata(tmp_path, {"keep_symbols": []})
        args = _args(tmp_path, "--model-metadata", str(model_metadata))

        with pytest.raises(SystemExit) as excinfo:
            export_slot_context.main(args)

        assert excinfo.value.code == 2
        assert "missing persistent_vars_cap" in capsys.readouterr().err
        assert not (tmp_path / "context_slot.json").exists()
