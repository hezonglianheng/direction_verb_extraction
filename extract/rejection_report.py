# encoding: utf8
"""拒绝事件、结果包路径与发布辅助。"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from file_paths import validate_output_paths
from syntax_backend.types import SourceRef


def plan_extract_artifacts(output: str | Path) -> tuple[Path, Path, Path]:
    """主文件、拒绝明细、manifest 的路径规划。"""
    main = Path(output)
    if main.suffix != ".jsonl":
        main = main.with_suffix(".jsonl")
    rejected = main.with_name(f"{main.stem}.rejected.jsonl")
    manifest = main.with_name(f"{main.stem}.extract-manifest.json")
    return main, rejected, manifest


def _source_dict(source: SourceRef | dict | None) -> dict | None:
    if source is None:
        return None
    if isinstance(source, dict):
        return dict(source)
    return asdict(source)


@dataclass
class RejectedEvent:
    scope: str
    status: str
    reason: str
    source: SourceRef | dict | None = None
    article_span: tuple[int, int] | None = None
    block_no: int | None = None
    sentence_no: int | None = None
    anchor: dict | None = None
    attempts: list[dict] = field(default_factory=list)
    detail: str | None = None
    length: int | None = None
    preview: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["source"] = _source_dict(self.source)
        return payload


def ensure_no_conflicts(
    inputs: Iterable[str | Path],
    outputs: Iterable[str | Path],
) -> None:
    """所有输出与输入、输出彼此之间不得指向同一文件。"""
    validate_output_paths(inputs, outputs)


class JsonlTempWriter:
    """同目录临时文件写入；``publish`` 才替换目标。"""

    def __init__(self, target: str | Path):
        self.target = Path(target)
        self.target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            dir=self.target.parent, prefix=f".{self.target.name}.", suffix=".tmp"
        )
        self.temp_path = Path(temp_name)
        self._handle = os.fdopen(fd, "w", encoding="utf-8")

    def write(self, payload: dict) -> None:
        self._handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def close(self) -> None:
        self._handle.close()

    def publish(self) -> None:
        self.close()
        self.temp_path.replace(self.target)

    def abort(self) -> None:
        try:
            self._handle.close()
        finally:
            self.temp_path.unlink(missing_ok=True)


class TextTempWriter:
    def __init__(self, target: str | Path):
        self.target = Path(target)
        self.target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            dir=self.target.parent, prefix=f".{self.target.name}.", suffix=".tmp"
        )
        self.temp_path = Path(temp_name)
        self._handle = os.fdopen(fd, "w", encoding="utf-8")

    def write(self, text: str) -> None:
        self._handle.write(text)

    def close(self) -> None:
        self._handle.close()

    def publish(self) -> None:
        self.close()
        self.temp_path.replace(self.target)

    def abort(self) -> None:
        try:
            self._handle.close()
        finally:
            self.temp_path.unlink(missing_ok=True)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def new_run_id() -> str:
    return uuid.uuid4().hex[:16]
