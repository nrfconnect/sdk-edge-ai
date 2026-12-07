#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

"""Export model_ota_context.json for a firmware build.

Combines the slot contexts from export_slot_context.py. The keep symbols of all Axon slots name
the entries of the firmware binding table, whose addresses are read from the linked firmware ELF.
"""

import argparse
import json
import struct
import sys
from collections.abc import Sequence
from pathlib import Path

from elf_symbols import read_symbol_bytes_batch
from helpers import atomic_write_if_changed
from model_contract import MODEL_IMAGE_FORMAT_VERSION, symbol_name_hash

BINDING_TABLE_SYMBOL = "model_ota_axon_binding_table"
BINDING_COUNT_SYMBOL = "model_ota_axon_binding_count"
CONTEXT_BINDINGS_KEY = "axon_bindings"


def read_binding_table(elf_path: Path, symbols: Sequence[str]) -> dict[str, int]:
    """Map the binding table linked into elf_path to symbol name -> address.

    The addresses are the ones the linker wrote, so a Thumb function carries bit 0, which is the
    value the loader compares the binding entries of a model image against.
    """
    contents = read_symbol_bytes_batch(elf_path, (BINDING_COUNT_SYMBOL, BINDING_TABLE_SYMBOL))
    count_data = contents[BINDING_COUNT_SYMBOL]
    if len(count_data) != 4:
        raise ValueError(f"{BINDING_COUNT_SYMBOL} is {len(count_data)} B, expected 4")
    (count,) = struct.unpack("<I", count_data)

    data = contents[BINDING_TABLE_SYMBOL]
    if len(data) != 8 * count:
        raise ValueError(f"{BINDING_TABLE_SYMBOL} is {len(data)} B, expected {count} entries")
    if count != len(symbols):
        raise ValueError(
            f"{BINDING_TABLE_SYMBOL} has {count} entries, slot contexts list {len(symbols)}"
        )

    by_hash = {symbol_name_hash(symbol): symbol for symbol in symbols}
    bindings: dict[str, int] = {}
    for name_hash, address in struct.iter_unpack("<II", data):
        symbol = by_hash.get(name_hash)
        if symbol is None:
            raise ValueError(f"{BINDING_TABLE_SYMBOL} hash 0x{name_hash:08X} not in keep symbols")
        bindings[symbol] = address

    if len(bindings) != count:
        raise ValueError(f"{BINDING_TABLE_SYMBOL} binds only {len(bindings)} of {count} symbols")

    return dict(sorted(bindings.items()))


def build_context(slots: list[dict], elf: Path, interlayer: int | None, psum: int | None) -> dict:
    """Build the firmware model OTA context from the slot contexts and the linked firmware ELF."""
    context: dict = {"format_version": MODEL_IMAGE_FORMAT_VERSION}
    if interlayer is not None:
        context["interlayer_buffer_size"] = interlayer
    if psum is not None:
        context["psum_buffer_size"] = psum
    keep_symbols = {symbol for slot in slots for symbol in slot.get("keep_symbols", ())}
    if keep_symbols:
        context[CONTEXT_BINDINGS_KEY] = read_binding_table(elf, sorted(keep_symbols))
    context["slots"] = slots
    return context


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--slot-context",
        type=Path,
        action="append",
        required=True,
        help="slot context JSON from export_slot_context.py (repeat for each slot)",
    )
    parser.add_argument(
        "--elf", type=Path, required=True, help="linked firmware ELF holding the Axon binding table"
    )
    parser.add_argument(
        "--interlayer-buffer-size", type=int, help="CONFIG_NRF_AXON_INTERLAYER_BUFFER_SIZE"
    )
    parser.add_argument("--psum-buffer-size", type=int, help="CONFIG_NRF_AXON_PSUM_BUFFER_SIZE")
    parser.add_argument(
        "--output", type=Path, required=True, help="output firmware model OTA context JSON"
    )
    args = parser.parse_args(argv)

    try:
        slots = [json.loads(path.read_text(encoding="utf-8")) for path in args.slot_context]
        context = build_context(slots, args.elf, args.interlayer_buffer_size, args.psum_buffer_size)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    atomic_write_if_changed(args.output, json.dumps(context, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
