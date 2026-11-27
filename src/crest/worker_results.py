# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""The worker's only writer: commit one trial's hardware fields.

Everything that writes a measurement goes through :class:`ResultSink`, so a
switch to per-trial result files changes only this module. The CSV sink uses
the host's own ``Report.measurement`` (``nas/protocol.py``), which rereads the
CSV under the host's lock and checks:

- the row is still the active one, with unchanged host columns and attempt
  identity;
- the row is still ``pending``;
- only hardware columns are written, with a terminal status.

It then replaces the file atomically and verifies the read-back. A row that
turned terminal meanwhile (host timeout) gives ``discarded_stale``. A row that
was replaced (restart with a new attempt ID, finalization, next trial
published, row gone) gives ``discarded_replaced``. Neither is retried or
overwritten, as the integration guide requires.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Dict, Mapping

WRITTEN = "written"
DISCARDED_STALE = "discarded_stale"
DISCARDED_REPLACED = "discarded_replaced"


@dataclass(frozen=True)
class CommitOutcome:
    """Result of one commit attempt."""

    outcome: str
    detail: str = ""

    @property
    def written(self) -> bool:
        """True if the measurement reached the shared state."""
        return self.outcome == WRITTEN


class ResultSink:
    """Interface: write the hardware fields for the row the worker started from."""

    def commit(self, initial: Mapping[str, str], updates: Mapping[str, object]) -> CommitOutcome:
        """Write ``updates`` (hardware columns only) for ``initial``'s attempt."""
        raise NotImplementedError


class CsvReportSink(ResultSink):
    """Write into the run folder's ``report.csv`` through the host's ``Report``."""

    def __init__(self, protocol: ModuleType, folder: Path, run_id: str):
        self.protocol = protocol
        self.report = protocol.Report(Path(folder), run_id)

    def commit(self, initial: Mapping[str, str], updates: Mapping[str, object]) -> CommitOutcome:
        p = self.protocol
        values: Dict[str, object] = {k: ("" if v is None else v) for k, v in updates.items()}
        unknown = set(values) - set(p.HW)
        if unknown:
            raise ValueError(f"not hardware columns: {sorted(unknown)}")
        try:
            self.report.measurement(dict(initial), values)
        except p.StaleSnapshot as exc:
            return CommitOutcome(DISCARDED_STALE, str(exc))
        except p.Conflict as exc:
            return CommitOutcome(DISCARDED_REPLACED, str(exc))
        return CommitOutcome(WRITTEN)
