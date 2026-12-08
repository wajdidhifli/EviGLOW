"""Atomic, verified checkpoints for completed experiment stages (no pickle)."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator

import numpy as np


def json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json_bytes(value)).hexdigest()


def array_fingerprint(array: np.ndarray) -> str:
    arr = np.ascontiguousarray(array)
    if arr.dtype.hasobject:
        raise ValueError("Object arrays cannot identify experiment inputs")
    h = hashlib.sha256()
    h.update(json_bytes({"shape": list(arr.shape), "dtype": arr.dtype.str}))
    h.update(arr.tobytes())
    return h.hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write(path: Path, payload: bytes) -> None:
    """Publish one fully written file using same-filesystem atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as f:
            temp_name = f.name
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_name, path)
    finally:
        if temp_name is not None and Path(temp_name).exists():
            Path(temp_name).unlink()


def atomic_json(path: Path, value: Any) -> None:
    atomic_write(path, json_bytes(value))


class StageStore:
    """Resume only committed stages with matching identities and verified data.

    A manifest is the commit marker. Arrays use immutable filenames and are fully
    published before the manifest, so interrupted writes cannot replace a valid
    checkpoint with half a new checkpoint. Uncommitted temporary files are ignored.
    A fit interrupted before completion is restarted; completed fits are reused.
    """

    def __init__(self, root: Path, identity: dict[str, Any], *, source_snapshot: dict[str, str] | None = None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        self.run_id = fingerprint(identity)
        path = self.root / "run_manifest.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old.get("run_id") != self.run_id or old.get("identity") != identity:
                raise ValueError("Run identity mismatch: use a new output directory; existing results were not changed")
        else:
            if any(self.root.iterdir()):
                raise ValueError("Refusing to adopt a nonempty output directory without a run manifest")
            atomic_json(path, {
                "schema_version": 1, "run_id": self.run_id, "identity": identity,
                "training_source_snapshot": source_snapshot or {},
            })
        self.hits = 0
        self.misses = 0

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """Prevent two processes from launching the same experiment simultaneously."""
        with (self.root / ".run.lock").open("a") as f:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("This experiment directory is already in use") from exc
            try:
                yield
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def _dir(self, key: str) -> Path:
        parts = Path(key).parts
        if not parts or Path(key).is_absolute() or any(p in (".", "..") for p in parts):
            raise ValueError("Checkpoint key must be a relative path without traversal")
        path = (self.root / "stages" / key).resolve()
        if not path.is_relative_to(self.root / "stages"):
            raise ValueError("Checkpoint key escapes the stage directory")
        return path

    def load(self, key: str, inputs: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
        directory = self._dir(key)
        marker = directory / "stage.json"
        if not marker.exists():
            self.misses += 1
            return None
        data = json.loads(marker.read_text())
        if data.get("run_id") != self.run_id or data.get("inputs") != inputs:
            raise ValueError(f"Checkpoint identity mismatch at {key}")
        expected_manifest_hash = data.pop("manifest_sha256", None)
        if fingerprint(data) != expected_manifest_hash:
            raise ValueError(f"Checkpoint metadata checksum mismatch at {key}")
        name = data["arrays_file"]
        if Path(name).name != name:
            raise ValueError("Invalid checkpoint array path")
        path = directory / name
        if file_hash(path) != data["arrays_sha256"]:
            raise ValueError(f"Checkpoint array checksum mismatch at {key}")
        with np.load(path, allow_pickle=False) as saved:
            arrays = {k: saved[k].copy() for k in saved.files}
        self._validate_arrays(arrays)
        self.hits += 1
        return arrays, data["result"]

    @staticmethod
    def _validate_arrays(arrays: dict[str, np.ndarray]) -> None:
        for key, value in arrays.items():
            arr = np.asarray(value)
            if arr.dtype.hasobject or not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid or non-finite checkpoint array: {key}")

    def save(self, key: str, inputs: dict[str, Any], arrays: dict[str, np.ndarray], result: dict[str, Any]) -> None:
        self._validate_arrays(arrays)
        # Validate JSON before publishing any array file.
        json_bytes(result)
        if self.load(key, inputs) is not None:
            raise ValueError(f"Refusing to overwrite completed stage {key}")
        directory = self._dir(key)
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".pending-", delete=False) as f:
            temp_path = Path(f.name)
            try:
                np.savez_compressed(f, **arrays)
                f.flush()
                os.fsync(f.fileno())
            except BaseException:
                temp_path.unlink(missing_ok=True)
                raise
        digest = file_hash(temp_path)
        array_path = directory / f"arrays-{digest}.npz"
        os.replace(temp_path, array_path)
        record = {
            "run_id": self.run_id, "inputs": inputs, "result": result,
            "arrays_file": array_path.name, "arrays_sha256": digest,
        }
        record["manifest_sha256"] = fingerprint(record)
        atomic_json(directory / "stage.json", record)
