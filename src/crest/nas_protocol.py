# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Load the NAS host's shared CSV protocol (``nas/protocol.py``) at runtime.

The hardware worker must use exactly the host's ``COLUMNS``, hardware-column
set ``HW``, ``Report`` commit rules and lock, so it imports them from the
course repo's ``crest_integration`` checkout instead of keeping a copy that
could drift. The path is ``--protocol`` (a ``protocol.py``), or the
``CREST_NAS_PROTOCOL`` environment variable, or ``nas/protocol.py`` under
``CREST_NAS_REPO``.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType
from typing import Optional

REQUIRED = ("COLUMNS", "HW", "TERMINAL", "Report", "Conflict", "StaleSnapshot", "fields", "atomic", "lock")


def protocol_path(explicit: Optional[Path] = None) -> Path:
    """Resolve the protocol.py to load."""
    if explicit is not None:
        return Path(explicit)
    if os.environ.get("CREST_NAS_PROTOCOL"):
        return Path(os.environ["CREST_NAS_PROTOCOL"])
    if os.environ.get("CREST_NAS_REPO"):
        return Path(os.environ["CREST_NAS_REPO"]) / "nas" / "protocol.py"
    raise FileNotFoundError("no NAS protocol.py: pass --protocol, or set CREST_NAS_PROTOCOL or CREST_NAS_REPO")


def load_protocol(path: Optional[Path] = None) -> ModuleType:
    """Import the host's protocol module from ``path`` and check its interface."""
    path = protocol_path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"NAS protocol not found: {path}")
    spec = importlib.util.spec_from_file_location("crest_nas_protocol", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    missing = [name for name in REQUIRED if not hasattr(module, name)]
    if missing:
        raise ImportError(f"{path} lacks {missing}; not the NAS shared CSV protocol")
    module.LOADED_FROM = str(path)
    return module
