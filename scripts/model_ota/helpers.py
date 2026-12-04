#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

"""Build-friendly file writes shared by the model OTA host tools."""

import contextlib
import os
import tempfile
from pathlib import Path

CONTEXT_BINDINGS_KEY = "axon_bindings"


def atomic_write_if_changed(path: Path, data: str) -> None:
    """Write path with data atomically, leaving it untouched when the contents match.

    Unchanged files keep their timestamp, so the build does not recompile their users.
    """
    payload = data.encode("utf-8")
    try:
        if path.read_bytes() == payload:
            return
    except FileNotFoundError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        raise
