"""监听目标 QQ 群，并维护尚未完成处理的消息队列。"""

from __future__ import annotations

import time
from collections import deque
from datetime import datetime
from typing import Any

from nonebot import on_message
from nonebot.adapters.onebot.v11 import Bot, Event, GroupMessageEvent


_target_group_id: int | None = None
_active_bot: Bot | None = None
_message_sequence = 0
_user_nicknames: dict[str, str] = {}
message_queue: deque[dict[str, Any]] = deque(maxlen=200)


def set_target_group(group_id: int | None) -> None:
    """设置唯一监听和发送消息的目标群。"""
    global _target_group_id
    _target_group_id = group_id


def get_target_group() -> int | None:
    """返回当前监听和发送消息所使用的群号。"""
    return _target_group_id


def get_active_bot() -> Bot | None:
    """返回目标群最近一次消息事件对应的 OneBot 实例。"""
    return _active_bot


def clear_message_history(through_record_id: int | None = None) -> None:
    """清除消息；指定记录 ID 时，只清除该窗口快照及更早的消息。"""
    if through_record_id is None:
        message_queue.clear()
        return
    while message_queue and int(message_queue[0]["record_id"]) <= through_record_id:
        message_queue.popleft()


def _append_message(
    *,
    user_id: int | str,
    nickname: str,
    message: str,
    timestamp: float,
    is_self: bool,
    source: str,
) -> None:
    global _message_sequence
    _message_sequence += 1
    qq_number = str(user_id)
    _user_nicknames[qq_number] = nickname
    message_queue.append(
        {
            "record_id": _message_sequence,
            "user_id": qq_number,
            "nickname": nickname,
            "is_self": is_self,
            "message": message,
            "time": datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": timestamp,
            "source": source,
        }
    )


def record_message(event: GroupMessageEvent) -> None:
    """记录 OneBot 上报的目标群纯文本消息。"""
    plain_text = event.get_plaintext().strip()
    if not plain_text:
        return
    is_self = str(event.user_id) == str(event.self_id)

    # 某些 OneBot 实现会回报由 API 发出的消息，避免与主动记录重复。
    if is_self and message_queue:
        latest = message_queue[-1]
        if (
            latest.get("source") == "outgoing"
            and latest.get("message") == plain_text
            and abs(float(event.time) - float(latest.get("timestamp", 0))) <= 5
        ):
            return

    nickname = event.sender.card or event.sender.nickname or str(event.user_id)
    _append_message(
        user_id=event.user_id,
        nickname=nickname,
        message=plain_text,
        timestamp=float(event.time),
        is_self=is_self,
        source="event",
    )


def record_sent_message(user_id: int | str, message: str) -> None:
    """主动记录 Bot 通过发送工具发出的消息。"""
    _append_message(
        user_id=user_id,
        nickname="Me",
        message=message,
        timestamp=time.time(),
        is_self=True,
        source="outgoing",
    )


def get_user_nickname(user_id: int | str) -> str | None:
    """返回监听期间见到的最新群名片；没有群名片时为 QQ 昵称。"""
    return _user_nicknames.get(str(user_id))


def get_recent_messages(count: int | None = None) -> list[dict[str, Any]]:
    """复制当前尚未处理的消息队列。"""
    messages = list(message_queue)
    if count is None:
        return messages
    if count <= 0:
        return []
    return messages[-count:]


msg_handler = on_message()


@msg_handler.handle()
async def handle_group_message(bot: Bot, event: Event) -> None:
    global _active_bot
    if isinstance(event, GroupMessageEvent) and event.group_id == _target_group_id:
        _active_bot = bot
        record_message(event)
