#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

"""Unit tests for helpers."""

import os
from pathlib import Path
from unittest.mock import patch

import helpers
import pytest


class TestAtomicWriteIfChanged:
    """atomic_write_if_changed on real files under tmp_path."""

    def test_creates_missing_file_and_parents(self, tmp_path: Path) -> None:
        path = tmp_path / "out" / "header.h"

        helpers.atomic_write_if_changed(path, "new\n")

        assert path.read_text(encoding="utf-8") == "new\n"

    def test_replaces_changed_file(self, tmp_path: Path) -> None:
        path = tmp_path / "header.h"
        path.write_text("old\n", encoding="utf-8")
        inode = path.stat().st_ino

        helpers.atomic_write_if_changed(path, "new\n")

        assert path.read_text(encoding="utf-8") == "new\n"
        assert path.stat().st_ino != inode

    def test_leaves_unchanged_file_alone(self, tmp_path: Path) -> None:
        path = tmp_path / "header.h"
        path.write_text("same\n", encoding="utf-8")
        inode = path.stat().st_ino

        with patch.object(helpers.tempfile, "mkstemp", wraps=helpers.tempfile.mkstemp) as mkstemp:
            helpers.atomic_write_if_changed(path, "same\n")

        mkstemp.assert_not_called()
        assert path.stat().st_ino == inode

    def test_removes_temporary_file_on_failure(self, tmp_path: Path) -> None:
        path = tmp_path / "header.h"
        path.write_text("old\n", encoding="utf-8")

        with (
            patch.object(helpers.os, "replace", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            helpers.atomic_write_if_changed(path, "new\n")

        assert os.listdir(tmp_path) == ["header.h"]
        assert path.read_text(encoding="utf-8") == "old\n"


class TestConfigIdentifier:
    """config_identifier on generated configuration headers."""

    MACRO_NAME = "MODEL_OTA_AXON_MODEL_SYM"

    def test_reads_requested_identifier(self, tmp_path: Path) -> None:
        path = tmp_path / "model_ota_axon_model_config.h"
        path.write_text(
            "#pragma once\n"
            "#define MODEL_OTA_AXON_MODEL_SYM_EXTRA other_model\n"
            "#define MODEL_OTA_AXON_MODEL_SYM model_demo\n"
            "#define MODEL_OTA_AXON_PERSISTENT_VARS_CAP 0\n",
            encoding="utf-8",
        )

        identifier = helpers.config_identifier(path, self.MACRO_NAME)

        assert identifier == "model_demo"

    @pytest.mark.parametrize(
        "text",
        (
            pytest.param("#define MODEL_OTA_AXON_MODEL_SYM_EXTRA model_demo\n", id="missing"),
            pytest.param("#define MODEL_OTA_AXON_MODEL_SYM 42\n", id="integer"),
            pytest.param("#define MODEL_OTA_AXON_MODEL_SYM model_demo + 1\n", id="expression"),
        ),
    )
    def test_rejects_missing_or_invalid_identifier(self, tmp_path: Path, text: str) -> None:
        path = tmp_path / "model_ota_axon_model_config.h"
        path.write_text(text, encoding="utf-8")

        with pytest.raises(ValueError, match=f"expected '#define {self.MACRO_NAME} <identifier>'"):
            helpers.config_identifier(path, self.MACRO_NAME)
