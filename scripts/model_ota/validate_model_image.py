#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

"""Validate a linked Axon model image and its raw binary representation."""

import argparse
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from elf_symbols import ElfSymbol, load_symbol_index, read_symbol_bytes
from helpers import config_identifier
from model_contract import (
    MODEL_IMAGE_BACKEND_AXON,
    MODEL_IMAGE_FORMAT_VERSION,
    MODEL_IMAGE_MAGIC,
)

MODEL_IMAGE_HEADER_SYMBOL = "model_image_header"
MODEL_IMAGE_START_SYMBOL = "__model_image_start"
MODEL_IMAGE_END_SYMBOL = "__model_image_end"

# Mirror the layouts of model_image_header and model_image_axon_backend
# in lib/model_ota/include/model_image.h.
MODEL_IMAGE_HEADER = struct.Struct("<IHBB5I20s")
AXON_BACKEND = struct.Struct("<5I")


@dataclass(frozen=True)
class ImageHeader:
    magic: int
    format_version: int
    backend: int
    reserved: int
    image_size: int
    model_version: int
    contract_hash: int
    name: int
    edgeai_params: int
    backend_bytes: bytes


def read_image_header(elf_path: Path) -> tuple[ImageHeader, bytes]:
    """Read the common header and the backend data from a linked model image."""
    data = read_symbol_bytes(elf_path, MODEL_IMAGE_HEADER_SYMBOL)
    if len(data) != MODEL_IMAGE_HEADER.size:
        raise ValueError(
            f"{elf_path}: {MODEL_IMAGE_HEADER_SYMBOL} is {len(data)} B, "
            f"expected {MODEL_IMAGE_HEADER.size} B"
        )

    return ImageHeader(*MODEL_IMAGE_HEADER.unpack(data)), data


def validate_axon_backend(
    header: ImageHeader, start: int, end: int, model_symbol: ElfSymbol
) -> None:
    """Validate the Axon backend fields of a model image."""
    model_ptr, _, _, binding_ptr, binding_count = AXON_BACKEND.unpack(header.backend_bytes)

    if header.edgeai_params != 0:
        raise ValueError("direct Axon image must not contain Edge AI runtime parameters")

    if model_ptr != model_symbol.address:
        raise ValueError(
            f"header model pointer 0x{model_ptr:X} does not match the ELF address "
            f"of {model_symbol.name!r} (0x{model_symbol.address:X})"
        )
    if not (start <= model_ptr < end and model_ptr + model_symbol.size <= end):
        raise ValueError(f"{model_symbol.name!r} extends outside the image")

    if binding_count == 0:
        if binding_ptr != 0:
            raise ValueError("binding pointer must be NULL when binding_count is zero")
    else:
        if binding_ptr == 0:
            raise ValueError("binding pointer is NULL but binding_count is non-zero")
        binding_size = binding_count * 8
        if not (start <= binding_ptr and binding_ptr + binding_size <= end):
            raise ValueError("Axon binding table extends outside the image")


def validate_linked_model_image(
    elf_path: Path,
    raw_bin: bytes,
    header: ImageHeader,
    header_data: bytes,
    image_link_addr: int,
    image_max_size: int,
    model_symbol: str,
) -> None:
    """Validate the linked model image."""
    if header.magic != MODEL_IMAGE_MAGIC:
        raise ValueError(f"invalid model image magic 0x{header.magic:08X}")
    if header.format_version != MODEL_IMAGE_FORMAT_VERSION:
        raise ValueError(
            f"unsupported image format version {header.format_version}, "
            f"expected {MODEL_IMAGE_FORMAT_VERSION}"
        )
    if header.reserved != 0:
        raise ValueError(f"reserved header byte must be zero, got {header.reserved}")

    index = load_symbol_index(elf_path)
    symbols = {}
    for name in (
        MODEL_IMAGE_START_SYMBOL,
        MODEL_IMAGE_END_SYMBOL,
        MODEL_IMAGE_HEADER_SYMBOL,
        model_symbol,
    ):
        symbol = index.unique(name)
        if symbol is None:
            raise ValueError(f"{elf_path}: missing symbol {name!r}")
        symbols[name] = symbol
    start = symbols[MODEL_IMAGE_START_SYMBOL].address
    end = symbols[MODEL_IMAGE_END_SYMBOL].address

    if start != image_link_addr:
        raise ValueError(f"image starts at 0x{start:X}, expected 0x{image_link_addr:X}")
    if symbols[MODEL_IMAGE_HEADER_SYMBOL].address != start:
        raise ValueError(f"{MODEL_IMAGE_HEADER_SYMBOL} is not at the start of the image")

    linker_size = end - start
    if linker_size < MODEL_IMAGE_HEADER.size:
        raise ValueError(f"linker extent {linker_size} B cannot hold the image header")
    if not header.image_size == linker_size == len(raw_bin):
        raise ValueError(
            f"image size mismatch: header declares {header.image_size} B, "
            f"linker extent is {linker_size} B, raw binary is {len(raw_bin)} B"
        )
    if linker_size > image_max_size:
        raise ValueError(f"image size {linker_size} B exceeds limit {image_max_size} B")

    if not raw_bin.startswith(header_data):
        raise ValueError("binary header does not match the ELF header")

    if not start <= header.name < end:
        raise ValueError(f"model name pointer 0x{header.name:X} lies outside the image")
    name_offset = header.name - start
    if raw_bin.find(b"\0", name_offset) == -1:
        raise ValueError("model name is not NUL-terminated within the image")

    validate_axon_backend(header, start, end, symbols[model_symbol])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--elf", type=Path, required=True, help="linked model image ELF")
    parser.add_argument("--bin", type=Path, required=True, help="raw, unsigned model image binary")
    parser.add_argument(
        "--image-link-addr",
        type=lambda value: int(value, 0),
        required=True,
        help="expected link address of the model image header",
    )
    parser.add_argument(
        "--image-max-size",
        type=lambda value: int(value, 0),
        required=True,
        help="maximum model image size in bytes, excluding the bootloader header",
    )
    parser.add_argument(
        "--config-header",
        type=Path,
        help="generated Axon private configuration header (required for Axon)",
    )
    args = parser.parse_args(argv)

    try:
        header, header_data = read_image_header(args.elf)

        # For now, only direct Axon is supported.
        if header.backend != MODEL_IMAGE_BACKEND_AXON:
            raise ValueError(f"unsupported model image backend {header.backend}")
        if args.config_header is None:
            raise ValueError("--config-header is required for Axon images")

        raw_bin = args.bin.read_bytes()
        model_symbol = config_identifier(args.config_header, "MODEL_OTA_AXON_MODEL_SYM")

        validate_linked_model_image(
            args.elf,
            raw_bin,
            header,
            header_data,
            args.image_link_addr,
            args.image_max_size,
            model_symbol,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
