"""Record what each pipeline stage reads: files under the project root and params.yaml keys.

Used by the end-to-end test to check that dvc.yaml declares every input of every stage, so that a change to
any of them makes the stage out of date.
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


class RecordingParams(dict):
    """A params dict that logs the dotted path of every value read (e.g. 'eval.batch_size')."""

    def __init__(self, data: dict, log: set[str], prefix: str = ""):
        super().__init__(data)
        self._log, self._prefix = log, prefix

    def _seen(self, key, value):
        path = f"{self._prefix}{key}"
        if isinstance(value, dict):
            return RecordingParams(value, self._log, path + ".")
        self._log.add(path)
        return value

    def __getitem__(self, key):
        return self._seen(key, super().__getitem__(key))

    def get(self, key, default=None):
        if key in self:
            return self[key]
        self._log.add(f"{self._prefix}{key}")
        return default

    def items(self):
        return [(k, self._seen(k, v)) for k, v in super().items()]

    def values(self):
        return [v for _, v in self.items()]


class StageAccess:
    """stage_hook for cxr_eval.pipeline.run_all: per stage, the params keys and project files it reads."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.params: dict[str, set[str]] = defaultdict(set)
        self.files: dict[str, set[str]] = defaultdict(set)
        self._stage: str | None = None
        self._busy = False
        sys.addaudithook(self._audit)  # cannot be removed; it is inert while no stage is active

    def __call__(self, name: str, params: dict):
        return RecordingParams(params, self.params[name]), self._active(name)

    @contextmanager
    def _active(self, name: str):
        original = pd.read_parquet

        def read_parquet(path, *args, **kwargs):  # pyarrow opens files without a Python audit event
            self._record(path)
            return original(path, *args, **kwargs)

        self._stage, pd.read_parquet = name, read_parquet
        try:
            yield
        finally:
            self._stage, pd.read_parquet = None, original

    def _audit(self, event: str, args: tuple) -> None:
        if self._stage is None or self._busy:
            return
        self._busy = True  # resolving a path may raise audit events of its own
        try:
            self._audit_event(event, args)
        finally:
            self._busy = False

    def _audit_event(self, event: str, args: tuple) -> None:
        if event == "open":
            path, mode, flags = args
            reading = (not any(c in mode for c in "wax+")) if isinstance(mode, str) else not (flags & _WRITE_FLAGS)
            if reading and isinstance(path, str | os.PathLike):
                self._record(path)
        elif event in ("os.scandir", "os.listdir") and isinstance(args[0], str | os.PathLike):
            self._record(args[0])

    def _record(self, path) -> None:
        try:
            rel = Path(path).resolve().relative_to(self.root)
        except (ValueError, OSError):
            return  # outside the project (library files, temp files, fonts)
        if self._stage is not None and rel.parts:
            self.files[self._stage].add(rel.as_posix())
