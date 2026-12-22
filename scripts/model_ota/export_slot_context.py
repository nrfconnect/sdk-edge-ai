#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

"""Export the context of one model slot for model_ota_context.json.

The contract hash is read back from the compiled model slot loader (see
MODEL_OTA_CONTRACT_HASH_EXPORT in lib/model_ota/include/model_ota_slot.h), as only the compiler
can evaluate it. An Axon slot also copies its model metadata from axon_elf.py inspect: the slot
capacities and the symbols its model image binds to.
"""

import argparse
import json
import struct
import sys
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

from elf_symbols import read_symbol_bytes
from helpers import atomic_write_if_changed


class Flavor(StrEnum):
    """Model flavor of a slot."""

    DIRECT_AXON = "direct_axon"


CONTRACT_HASH_SYMBOL = "model_ota_contract_hash"
MODEL_METADATA_FIELDS = (
    "keep_symbols",
    "persistent_vars_cap",
    "packed_output_bytes",
    "input_vector_cnt",
)


def read_contract_hash(slot_obj: Path) -> int:
    """Read the contract hash the compiler folded into the model slot loader object."""
    data = read_symbol_bytes(slot_obj, CONTRACT_HASH_SYMBOL)
    if len(data) != 4:
        raise ValueError(f"{slot_obj}: {CONTRACT_HASH_SYMBOL} is {len(data)} B, expected 4")
    return struct.unpack("<I", data)[0]


def load_model_metadata(model_metadata: Path) -> dict:
    """Load the fields of a model metadata file that the slot context carries."""
    payload = json.loads(model_metadata.read_text(encoding="utf-8"))
    missing = [field for field in MODEL_METADATA_FIELDS if field not in payload]
    if missing:
        raise ValueError(f"{model_metadata}: missing {', '.join(missing)}")
    return {field: payload[field] for field in MODEL_METADATA_FIELDS}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--slot-obj", type=Path, required=True, help="compiled model slot loader object"
    )
    parser.add_argument("--target", required=True, help="model slot ID")
    parser.add_argument(
        "--flavor", type=Flavor, choices=list(Flavor), required=True, help="model flavor"
    )
    parser.add_argument(
        "--partition-nodelabel", required=True, help="devicetree node label of the model partition"
    )
    parser.add_argument("--partition-addr", type=int, required=True)
    parser.add_argument("--partition-size", type=int, required=True)
    parser.add_argument("--model-image-offset", type=int, required=True)
    parser.add_argument(
        "--model-metadata",
        type=Path,
        help="model metadata from axon_elf.py inspect (required for Axon)",
    )
    parser.add_argument("--output", type=Path, required=True, help="output slot context JSON")

    args = parser.parse_args(argv)
    if args.flavor == Flavor.DIRECT_AXON and args.model_metadata is None:
        parser.error(f"--model-metadata is required for the {Flavor.DIRECT_AXON} flavor")

    slot = {
        "target": args.target,
        "flavor": args.flavor,
        "partition_nodelabel": args.partition_nodelabel,
        "partition_addr": args.partition_addr,
        "partition_size": args.partition_size,
        "model_image_offset": args.model_image_offset,
    }

    try:
        slot["contract_hash"] = read_contract_hash(args.slot_obj)
        if args.model_metadata is not None:
            slot.update(load_model_metadata(args.model_metadata))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    atomic_write_if_changed(args.output, json.dumps(slot, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
