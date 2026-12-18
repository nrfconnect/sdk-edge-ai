#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

"""Model-only update over SMP: flashed okay_nordic_v1 is replaced by a rebuilt okay_nordic_v2."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from twister_harness import DeviceAdapter, MCUmgr

MODEL_IMAGE_INDEX = 1
MODEL_IMAGE_BIN = "model_ota/okay_nordic/model_image.signed.bin"


@contextmanager
def serial_released(dut: DeviceAdapter) -> Iterator[None]:
    """Hand the UART over to mcumgr and give it back to the DUT afterwards."""
    dut.disconnect()
    try:
        yield
    finally:
        dut.connect()


def check_boot(dut: DeviceAdapter, name: str, version: int) -> None:
    """Check that the boot loads model image NAME at VERSION and the ztest suite passes."""
    lines = dut.readlines_until(regex="PROJECT EXECUTION", timeout=10)
    loaded = f"Loaded Axon model image '{name}' version 0x{version:08x}"
    assert any(loaded in line for line in lines), f"no '{loaded}' in boot log"
    assert "PROJECT EXECUTION SUCCESSFUL" in lines[-1]


def test_model_update(dut: DeviceAdapter, mcumgr: MCUmgr) -> None:
    check_boot(dut, "okay_nordic_v1", 0x01020003)

    config = dut.device_config
    v2_bin = Path(config.build_dir, "model_v2", config.app_build_dir.name, MODEL_IMAGE_BIN)
    with serial_released(dut):
        mcumgr.image_upload(v2_bin, slot=MODEL_IMAGE_INDEX, timeout=120)

    dut.clear_buffer()
    with serial_released(dut):
        mcumgr.reset_device()

    check_boot(dut, "okay_nordic_v2", 0x02000000)
