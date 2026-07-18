"""监听目标 QQ 群，并持久化滚动历史与待处理游标。"""

from __future__ import annotations

import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

from nonebot import get_bots, on_message
from nonebot.adapters.onebot.v11 import Bot, Event, GroupMessageEvent

from .storage import atomic_write_json, read_json


ROOT = Path(__file__).resolve().parents[2]
CHAT_STATE_FILE = ROOT / "data" / "chat_state.json"
HISTORY_LIMIT = 300


def _load_state() -> dict[str, Any]:
    state = read_json(
        CHAT_STATE_FILE,
        {"sequence": 0, "processed_through": 0, "history": []},
    )
    if not isinstance(state, dict) or not isinstance(state.get("history"), list):
        raise ValueError("chat_state.json 格式无效")
    return state


_state = _load_state()
_message_sequence = int(_state.get("sequence", 0))
_processed_through = int(_state.get("processed_through", 0))
chat_history: deque[dict[str, Any]] = deque(_state["history"], maxlen=HISTORY_LIMIT)
_user_nicknames: dict[str, str] = {
    str(item["user_id"]): str(item.get("nickname") or item["user_id"])
    for item in chat_history
}
_target_group_id: int | None = None
_active_bot: Bot | None = None


def _persist_state() -> None:
    atomic_write_json(
        CHAT_STATE_FILE,
        {
            "sequence": _message_sequence,
            "processed_through": _processed_through,
            "history": list(chat_history),
        },
    )


def set_target_group(group_id: int | None) -> None:
    global _target_group_id
    _target_group_id = group_id


def get_target_group() -> int | None:
    return _target_group_id


def get_active_bot() -> Bot | None:
    if _active_bot is not None:
        return _active_bot
    bots = get_bots()
    if len(bots) == 1:
        return next(iter(bots.values()))
    return None


def get_processed_through() -> int:
    return _processed_through


def mark_processed_through(record_id: int) -> None:
    """推进待处理游标，但保留滚动聊天历史。"""
    global _processed_through
    _processed_through = max(_processed_through, record_id)
    _persist_state()


def _normalise_segments(event: GroupMessageEvent) -> tuple[str, list[dict[str, str]], list[str], str | None]:
    rendered: list[str] = []
    segments: list[dict[str, str]] = []
    mentions: list[str] = []
    reply_to: str | None = None

    for segment in event.message:
        segment_type = str(segment.type)
        data = {str(key): str(value) for key, value in segment.data.items() if value is not None}
        if segment_type == "text":
            text = data.get("text", "")
            rendered.append(text)
            segments.append({"type": "text", "text": text})
        elif segment_type == "at":
            target = data.get("qq", "")
            mentions.append(target)
            rendered.append(f"@{target}")
            segments.append({"type": "at", "target": target})
        elif segment_type == "reply":
            reply_to = data.get("id")
            rendered.append(f"[回复消息 {reply_to or '未知'}]")
            segments.append({"type": "reply", "message_id": reply_to or ""})
        elif segment_type == "image":
            rendered.append("[图片]")
            segments.append({"type": "image", "summary": data.get("summary", "")})
        elif segment_type == "face":
            rendered.append(f"[表情 {data.get('id', '')}]".rstrip())
            segments.append({"type": "face", "id": data.get("id", "")})
        elif segment_type == "record":
            rendered.append("[语音]")
            segments.append({"type": "record"})
        elif segment_type == "video":
            rendered.append("[视频]")
            segments.append({"type": "video"})
        elif segment_type == "file":
            rendered.append(f"[文件 {data.get('name', '')}]".rstrip())
            segments.append({"type": "file", "name": data.get("name", "")})
        else:
            rendered.append(f"[{segment_type}]")
            segments.append({"type": segment_type})

    return "".join(rendered).strip(), segments, mentions, reply_to


def _append_message(
    *,
    user_id: int | str,
    nickname: str,
    message: str,
    timestamp: float,
    is_self: bool,
    source: str,
    segments: list[dict[str, str]],
    mentions: list[str] | None = None,
    reply_to: str | None = None,
    target: str | None = None,
) -> dict[str, Any]:
    global _message_sequence
    _message_sequence += 1
    qq_number = str(user_id)
    _user_nicknames[qq_number] = nickname
    record = {
        "record_id": _message_sequence,
        "user_id": qq_number,
        "nickname": nickname,
        "is_self": is_self,
        "message": message,
        "time": datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S"),
        "timestamp": timestamp,
        "source": source,
        "segments": segments,
        "mentions": mentions or [],
        "reply_to": reply_to,
        "target": target,
    }
    chat_history.append(record)
    _persist_state()
    return record


def record_message(event: GroupMessageEvent) -> None:
    rendered, segments, mentions, reply_to = _normalise_segments(event)
    if not rendered:
        return
    is_self = str(event.user_id) == str(event.self_id)

    if is_self and chat_history:
        latest = chat_history[-1]
        if (
            latest.get("source") == "outgoing"
            and latest.get("message") == event.get_plaintext().strip()
            and abs(float(event.time) - float(latest.get("timestamp", 0))) <= 5
        ):
            return

    nickname = event.sender.card or event.sender.nickname or str(event.user_id)
    _append_message(
        user_id=event.user_id,
        nickname=nickname,
        message=rendered,
        timestamp=float(event.time),
        is_self=is_self,
        source="event",
        segments=segments,
        mentions=mentions,
        reply_to=reply_to,
    )


def record_sent_message(user_id: int | str, message: str, target: str | None = None) -> None:
    segments = []
    if target:
        segments.append({"type": "at", "target": target})
    segments.append({"type": "text", "text": message})
    _append_message(
        user_id=user_id,
        nickname="Me",
        message=message,
        timestamp=time.time(),
        is_self=True,
        source="outgoing",
        segments=segments,
        mentions=[target] if target else [],
        target=target,
    )


def get_user_nickname(user_id: int | str) -> str | None:
    return _user_nicknames.get(str(user_id))


def get_context_messages(limit: int = 120) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    return list(chat_history)[-limit:]


def get_pending_human_messages() -> list[dict[str, Any]]:
    return [
        item
        for item in chat_history
        if int(item["record_id"]) > _processed_through and not item.get("is_self")
    ]


def latest_human_message_time() -> float | None:
    pending = get_pending_human_messages()
    return float(pending[-1]["timestamp"]) if pending else None


def latest_bot_message_time() -> float | None:
    for item in reversed(chat_history):
        if item.get("is_self") and item.get("source") == "outgoing":
            return float(item["timestamp"])
    return None


msg_handler = on_message()


@msg_handler.handle()
async def handle_group_message(bot: Bot, event: Event) -> None:
    global _active_bot
    if isinstance(event, GroupMessageEvent) and event.group_id == _target_group_id:
        _active_bot = bot
        record_message(event)
