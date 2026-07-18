"""提供给 DeepSeek 使用的 QQ 群聊与记忆工具。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict

from .api import EndThisChat
from .message import (
    get_active_bot,
    get_target_group,
    get_user_nickname,
    record_sent_message,
)


PEOPLE_FILE = Path(__file__).resolve().parents[2] / "people.json"
MEMORY_FILE = Path(__file__).resolve().parents[2] / "memory.md"
DEFAULT_DESCRIPTION = "刚刚认识，还不熟悉"


class _RequiredOutgoingMessage(TypedDict):
    message: str


class OutgoingMessage(_RequiredOutgoingMessage, total=False):
    target: int | str | None


def _load_people() -> dict[str, dict[str, str]]:
    if not PEOPLE_FILE.exists():
        return {}
    with PEOPLE_FILE.open("r", encoding="utf-8") as file:
        people: Any = json.load(file)
    if not isinstance(people, dict):
        raise ValueError("people.json 必须是以 QQ 号为键的 JSON 对象")
    return people


def _save_people(people: dict[str, dict[str, str]]) -> None:
    PEOPLE_FILE.write_text(
        json.dumps(people, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def search_user(user_id: list[int | str]) -> dict[str, dict[str, str]]:
    """查询一个或多个群友的资料。user_id 必须是 QQ 号列表。本工具可在同一对话窗口内多次调用；查询不存在的 QQ 号时，会使用监听到的群名片或 QQ 昵称创建 people.json 词条，初始描述为“刚刚认识，还不熟悉”。若之后需要调用 editor_user，必须先在当前窗口查询对应 QQ 号。"""
    if not user_id:
        raise ValueError("user_id 列表不能为空")

    people = _load_people()
    result: dict[str, dict[str, str]] = {}
    changed = False

    for item in user_id:
        qq_number = str(item).strip()
        if not qq_number:
            raise ValueError("user_id 中不能包含空值")
        profile = people.get(qq_number)
        if profile is None:
            profile = {
                "nickname": get_user_nickname(qq_number) or qq_number,
                "description": DEFAULT_DESCRIPTION,
            }
            people[qq_number] = profile
            changed = True
        result[qq_number] = {
            "nickname": str(profile.get("nickname", qq_number)),
            "description": str(profile.get("description", DEFAULT_DESCRIPTION)),
        }

    if changed:
        _save_people(people)
    return result


def editor_user(
    user_id: int | str,
    nickname: str = "",
    description: str = "",
) -> dict[str, str]:
    """更新 Bot 对某位群友的称呼或印象。本工具可在同一对话窗口内多次调用，但对应 QQ 号必须已在当前窗口通过 search_user 查询。user_id 必填；nickname 或 description 为空时保留原值，非空时写入 people.json。只记录相对稳定、以后仍有帮助的信息，不要把一次性的聊天内容当作长期印象。"""
    qq_number = str(user_id).strip()
    if not qq_number:
        raise ValueError("user_id 不能为空")

    people = _load_people()
    profile = people.get(qq_number)
    if profile is None:
        raise KeyError(f"用户 {qq_number} 不存在，请先调用 search_user")

    changed = False
    if nickname.strip():
        profile["nickname"] = nickname.strip()
        changed = True
    if description.strip():
        profile["description"] = description.strip()
        changed = True
    if changed:
        _save_people(people)

    return {
        "user_id": qq_number,
        "nickname": str(profile.get("nickname", "")),
        "description": str(profile.get("description", "")),
    }


async def send_message(messages: list[OutgoingMessage]) -> list[dict[str, str]]:
    """向当前目标群发送消息。本工具在每个对话窗口内最多调用一次，但一次调用可按列表顺序发送多条消息。每项的 message 必填且不可为空；target 可省略，填写 QQ 号时会在该条消息开头 @ 对方。所有真正说给群友的话都必须通过本工具发送，不要把普通 assistant 文本当作已发送消息。"""
    if not messages:
        raise ValueError("messages 列表不能为空")

    bot = get_active_bot()
    group_id = get_target_group()
    if bot is None:
        raise RuntimeError("尚未收到目标群消息，无法确定要使用的 Bot")
    if group_id is None:
        raise RuntimeError("尚未设置目标群号")

    from nonebot.adapters.onebot.v11 import MessageSegment

    results: list[dict[str, str]] = []
    for item in messages:
        content = str(item.get("message") or "").strip()
        if not content:
            raise ValueError("message 不能为空")

        target = item.get("target")
        if target is not None and str(target).strip():
            qq_number = str(target).strip()
            outbound = MessageSegment.at(int(qq_number)) + MessageSegment.text(f" {content}")
        else:
            qq_number = ""
            outbound = MessageSegment.text(content)

        await bot.send_group_msg(group_id=group_id, message=outbound)
        record_sent_message(bot.self_id, content)
        results.append({"message": content, "target": qq_number})

    return results


def editor_memory(text: str) -> dict[str, str | int]:
    """更新 Bot 自己的跨轮长期记忆。本工具在每个对话窗口内最多调用一次；text 应包含更新后的完整 memory.md，而不是只包含增量片段，因为调用会覆盖旧文件。这里记录自己的经历、关系理解、长期计划和以后应记住的事情；对具体群友的称呼与印象应使用 editor_user。传入空文本可清空记忆。"""
    MEMORY_FILE.write_text(text.strip() + "\n", encoding="utf-8")
    return {"status": "updated", "characters": len(text)}


def end_this_chat() -> None:
    """结束当前对话窗口，无需参数。决定不说话时直接调用；若已调用其他工具，则应把它作为最后一个且单独的工具调用。调用后当前工具消息链会被丢弃，程序等待一分钟，再清理本窗口已处理的聊天快照并用期间新收到的消息和最新 memory.md 创建下一窗口。"""
    raise EndThisChat
