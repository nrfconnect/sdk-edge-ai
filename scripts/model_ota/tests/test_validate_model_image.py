#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

"""Unit tests for validate_model_image."""

import struct
from dataclasses import astuple, replace
from pathlib import Path
from unittest.mock import patch

import pytest
import validate_model_image
from elf_symbols import ElfSymbol, SymbolIndex

START = 0x102020
SIZE = 0x100
END = START + SIZE
NAME_OFFSET = 0x30
MODEL = ElfSymbol("model_demo", START + 0x40, 32, "STB_GLOBAL", "STT_OBJECT", 1)
HEADER = validate_model_image.ImageHeader(
    magic=0xBF6D98BB,
    format_version=0,
    backend=1,
    reserved=0,
    image_size=SIZE,
    model_version=0x10000,
    contract_hash=0,
    name=START + NAME_OFFSET,
    edgeai_params=0,
    backend_bytes=struct.pack("<5I", MODEL.address, 0, 0, 0, 0),
)


class TestReadImageHeader:
    """Decoding the model image header read from a linked ELF."""

    def test_decodes_header_and_returns_original_bytes(self, tmp_path: Path) -> None:
        elf = tmp_path / "model_image.elf"
        backend_data = bytes(range(20))
        data = (
            struct.pack(
                "<IHBB5I",
                0xBF6D98BB,
                0,
                1,
                0,
                256,
                0x10000,
                0x12345678,
                0x102060,
                0,
            )
            + backend_data
        )

        with patch.object(
            validate_model_image, "read_symbol_bytes", autospec=True, return_value=data
        ) as read:
            header, raw_header = validate_model_image.read_image_header(elf)

        read.assert_called_once_with(elf, "model_image_header")
        assert header == validate_model_image.ImageHeader(
            magic=0xBF6D98BB,
            format_version=0,
            backend=1,
            reserved=0,
            image_size=256,
            model_version=0x10000,
            contract_hash=0x12345678,
            name=0x102060,
            edgeai_params=0,
            backend_bytes=backend_data,
        )
        assert raw_header == data

    @pytest.mark.parametrize("size", (47, 49), ids=("too-short", "too-long"))
    def test_rejects_wrong_header_size(self, tmp_path: Path, size: int) -> None:
        elf = tmp_path / "model_image.elf"
        with (
            patch.object(validate_model_image, "read_symbol_bytes", return_value=bytes(size)),
            pytest.raises(ValueError, match=f"model_image_header is {size} B, expected 48 B"),
        ):
            validate_model_image.read_image_header(elf)


class TestValidateAxonBackend:
    """Model pointer and binding table checks for a direct Axon image."""

    START = 0x102020
    END = START + 0x100
    MODEL = ElfSymbol("model_demo", START + 0x40, 32, "STB_GLOBAL", "STT_OBJECT", 1)
    BINDING_ADDR = START + 0x80

    def _header(
        self,
        model_ptr: int = MODEL.address,
        binding_ptr: int = BINDING_ADDR,
        binding_count: int = 2,
        edgeai_params: int = 0,
    ) -> validate_model_image.ImageHeader:
        return validate_model_image.ImageHeader(
            magic=0xBF6D98BB,
            format_version=0,
            backend=1,
            reserved=0,
            image_size=self.END - self.START,
            model_version=0x10000,
            contract_hash=0,
            name=self.START + 0x30,
            edgeai_params=edgeai_params,
            backend_bytes=struct.pack("<5I", model_ptr, 0, 0, binding_ptr, binding_count),
        )

    @pytest.mark.parametrize(
        ("binding_ptr", "binding_count"),
        (
            pytest.param(BINDING_ADDR, 2, id="with-bindings"),
            pytest.param(0, 0, id="without-bindings"),
        ),
    )
    def test_accepts_valid_backend(self, binding_ptr: int, binding_count: int) -> None:
        header = self._header(binding_ptr=binding_ptr, binding_count=binding_count)

        validate_model_image.validate_axon_backend(header, self.START, self.END, self.MODEL)

    @pytest.mark.parametrize(
        ("overrides", "match"),
        (
            pytest.param(
                {"edgeai_params": START + 0x30}, "Edge AI runtime parameters", id="edgeai-params"
            ),
            pytest.param(
                {"model_ptr": START + 0x44}, "does not match the ELF address", id="wrong-model"
            ),
            pytest.param(
                {"binding_count": 0}, "must be NULL when binding_count is zero", id="non-null"
            ),
            pytest.param({"binding_ptr": 0}, "is NULL but binding_count is non-zero", id="null"),
            pytest.param(
                {"binding_ptr": END - 8}, "binding table extends outside the image", id="overrun"
            ),
        ),
    )
    def test_rejects_invalid_backend(self, overrides: dict[str, int], match: str) -> None:
        header = self._header(**overrides)

        with pytest.raises(ValueError, match=match):
            validate_model_image.validate_axon_backend(header, self.START, self.END, self.MODEL)

    def test_rejects_model_extending_outside_image(self) -> None:
        header = self._header()
        end = self.MODEL.address + self.MODEL.size - 1

        with pytest.raises(ValueError, match="'model_demo' extends outside the image"):
            validate_model_image.validate_axon_backend(header, self.START, end, self.MODEL)


class TestValidateLinkedModelImage:
    """Consistency checks between the image header, ELF symbols, and raw binary."""

    SYMBOLS = (
        ElfSymbol("__model_image_start", START, 0, "STB_GLOBAL", "STT_NOTYPE", 1),
        ElfSymbol("__model_image_end", END, 0, "STB_GLOBAL", "STT_NOTYPE", 1),
        ElfSymbol("model_image_header", START, 48, "STB_GLOBAL", "STT_OBJECT", 1),
        MODEL,
    )

    def _validate(
        self,
        header: validate_model_image.ImageHeader = HEADER,
        symbols: tuple[ElfSymbol, ...] = SYMBOLS,
        raw_bin: bytes | None = None,
        max_size: int = SIZE,
    ) -> None:
        header_data = struct.pack("<IHBB5I20s", *astuple(header))
        if raw_bin is None:
            header_with_padding = header_data.ljust(NAME_OFFSET, b"\0")
            image_with_name = header_with_padding + b"demo\0"
            raw_bin = image_with_name.ljust(SIZE, b"\0")

        with patch.object(
            validate_model_image,
            "load_symbol_index",
            autospec=True,
            return_value=SymbolIndex.build(symbols),
        ):
            validate_model_image.validate_linked_model_image(
                Path("model_image.elf"),
                raw_bin,
                header,
                header_data,
                START,
                max_size,
                MODEL.name,
            )

    def test_accepts_valid_image(self) -> None:
        self._validate()

    @pytest.mark.parametrize(
        ("overrides", "match"),
        (
            pytest.param({"magic": 0}, "invalid model image magic", id="magic"),
            pytest.param({"format_version": 1}, "unsupported image format version", id="version"),
            pytest.param({"reserved": 1}, "reserved header byte must be zero", id="reserved"),
            pytest.param({"image_size": SIZE - 1}, "image size mismatch", id="declared-size"),
            pytest.param({"name": END}, "model name pointer .* lies outside", id="name-at-end"),
        ),
    )
    def test_rejects_invalid_header(self, overrides: dict[str, int], match: str) -> None:
        invalid_header = replace(HEADER, **overrides)

        with pytest.raises(ValueError, match=match):
            self._validate(header=invalid_header)

    @pytest.mark.parametrize(
        ("symbol_name", "address", "match"),
        (
            pytest.param("__model_image_start", START + 4, "image starts at", id="start"),
            pytest.param(
                "model_image_header", START + 4, "is not at the start of the image", id="header"
            ),
            pytest.param(
                "__model_image_end", START + 47, "cannot hold the image header", id="extent"
            ),
        ),
    )
    def test_rejects_invalid_linker_address(
        self, symbol_name: str, address: int, match: str
    ) -> None:
        symbols = tuple(
            replace(symbol, address=address) if symbol.name == symbol_name else symbol
            for symbol in self.SYMBOLS
        )

        with pytest.raises(ValueError, match=match):
            self._validate(symbols=symbols)

    def test_rejects_image_exceeding_size_limit(self) -> None:
        with pytest.raises(ValueError, match="exceeds limit"):
            self._validate(max_size=SIZE - 1)

    def test_rejects_truncated_binary(self) -> None:
        with pytest.raises(ValueError, match="image size mismatch"):
            self._validate(raw_bin=bytes(SIZE - 1))

    def test_rejects_binary_with_different_header(self) -> None:
        with pytest.raises(ValueError, match="binary header does not match the ELF header"):
            self._validate(raw_bin=bytes(SIZE))

    def test_rejects_unterminated_model_name(self) -> None:
        header_data = struct.pack("<IHBB5I20s", *astuple(HEADER))
        raw_bin = header_data.ljust(NAME_OFFSET, b"\0").ljust(SIZE, b"x")

        with pytest.raises(ValueError, match="model name is not NUL-terminated"):
            self._validate(raw_bin=raw_bin)

    def test_rejects_missing_model_symbol(self) -> None:
        with pytest.raises(ValueError, match="missing symbol 'model_demo'"):
            self._validate(symbols=self.SYMBOLS[:-1])


class TestMain:
    """Command-line arguments and exit status."""

    HEADER_DATA = struct.pack("<IHBB5I20s", *astuple(HEADER))

    @staticmethod
    def _argv(tmp_path: Path, *, include_config: bool = True) -> list[str]:
        argv = [
            "--elf",
            str(tmp_path / "model_image.elf"),
            "--bin",
            str(tmp_path / "model_image.bin"),
            "--image-link-addr",
            "0x102020",
            "--image-max-size",
            "0x100",
        ]
        if include_config:
            argv.extend(["--config-header", str(tmp_path / "axon_config.h")])
        return argv

    def test_passes_image_and_config_to_validator(self, tmp_path: Path) -> None:
        raw_bin = self.HEADER_DATA + b"demo\0"
        (tmp_path / "model_image.bin").write_bytes(raw_bin)
        (tmp_path / "axon_config.h").write_text(
            "#define MODEL_OTA_AXON_MODEL_SYM model_demo\n",
            encoding="utf-8",
        )

        with (
            patch.object(
                validate_model_image,
                "read_image_header",
                autospec=True,
                return_value=(HEADER, self.HEADER_DATA),
            ) as read_header,
            patch.object(
                validate_model_image, "validate_linked_model_image", autospec=True
            ) as validate,
        ):
            result = validate_model_image.main(self._argv(tmp_path))

        assert result == 0
        elf_path = tmp_path / "model_image.elf"
        read_header.assert_called_once_with(elf_path)
        validate.assert_called_once_with(
            elf_path, raw_bin, HEADER, self.HEADER_DATA, 0x102020, 0x100, "model_demo"
        )

    @pytest.mark.parametrize(
        ("backend", "include_config", "match"),
        (
            pytest.param(1, False, "--config-header is required for Axon", id="missing-config"),
            pytest.param(255, True, "unsupported model image backend 255", id="unknown-backend"),
            pytest.param(1, True, "model_image.bin", id="missing-binary"),
        ),
    )
    def test_exits_with_usage_error(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        backend: int,
        include_config: bool,
        match: str,
    ) -> None:
        header = replace(HEADER, backend=backend)
        header_data = struct.pack("<IHBB5I20s", *astuple(header))
        argv = self._argv(tmp_path, include_config=include_config)

        with (
            patch.object(
                validate_model_image,
                "read_image_header",
                autospec=True,
                return_value=(header, header_data),
            ),
            pytest.raises(SystemExit) as excinfo,
        ):
            validate_model_image.main(argv)

        assert excinfo.value.code == 2
        assert match in capsys.readouterr().err
