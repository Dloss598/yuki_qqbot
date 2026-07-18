"""持久化单个 DeepSeek 对话窗口的执行状态。"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .storage import atomic_write_json, read_json


WINDOW_FILE = Path(__file__).resolve().parents[2] / "data" / "window_state.json"


@dataclass
class ConversationWindow:
    window_id: str
    prompt: str
    cutoff_record_id: int
    created_at: float
    status: str = "active"
    queried_user_ids: list[str] = field(default_factory=list)
    send_message_used: bool = False
    editor_memory_used: bool = False
    web_search_count: int = 0
    tool_journal: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def create(cls, prompt: str, cutoff_record_id: int) -> ConversationWindow:
        window = cls(
            window_id=uuid.uuid4().hex,
            prompt=prompt,
            cutoff_record_id=cutoff_record_id,
            created_at=time.time(),
        )
        window.save()
        return window

    @classmethod
    def load(cls) -> ConversationWindow | None:
        raw = read_json(WINDOW_FILE, None)
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError("window_state.json 必须是 JSON 对象")
        return cls(**raw)

    def save(self) -> None:
        atomic_write_json(WINDOW_FILE, asdict(self))

    def finish(self) -> None:
        self.status = "ended"
        self.save()

    @staticmethod
    def clear() -> None:
        if WINDOW_FILE.exists():
            WINDOW_FILE.unlink()

    @staticmethod
    def operation_key(tool_name: str, arguments: Any) -> str:
        encoded = json.dumps(
            {"tool": tool_name, "arguments": arguments},
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def completed_result(self, tool_name: str, arguments: Any) -> Any | None:
        record = self.tool_journal.get(self.operation_key(tool_name, arguments))
        if record and record.get("status") == "completed":
            return record.get("result")
        return None

    def record_started(self, tool_name: str, arguments: Any) -> str:
        key = self.operation_key(tool_name, arguments)
        self.tool_journal[key] = {
            "tool": tool_name,
            "arguments": arguments,
            "status": "started",
            "started_at": time.time(),
        }
        self.save()
        return key

    def record_completed(self, key: str, result: Any) -> None:
        record = self.tool_journal[key]
        record.update({"status": "completed", "result": result, "completed_at": time.time()})
        self.save()

    def record_failed(self, key: str, error: Exception) -> None:
        record = self.tool_journal[key]
        record.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        self.save()
