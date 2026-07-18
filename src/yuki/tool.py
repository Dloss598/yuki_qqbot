"""提供给 DeepSeek 使用的 QQ 群聊与记忆工具。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, TypedDict

from .api import EndThisChat
from .message import (
    get_active_bot,
    get_target_group,
    get_user_nickname,
    record_sent_message,
)
from .storage import atomic_write_json, atomic_write_text, read_json


PEOPLE_FILE = Path(__file__).resolve().parents[2] / "people.json"
MEMORY_FILE = Path(__file__).resolve().parents[2] / "memory.md"
MEMORY_BACKUP_FILE = Path(__file__).resolve().parents[2] / "memory.md.bak"
DEFAULT_DESCRIPTION = "刚刚认识，还不熟悉"
MAX_MEMORY_CHARS = 12_000
MAX_OUTGOING_MESSAGES = 3
MAX_OUTGOING_MESSAGE_CHARS = 500


class _RequiredOutgoingMessage(TypedDict):
    message: str


class OutgoingMessage(_RequiredOutgoingMessage, total=False):
    target: int | str | None


def _load_people() -> dict[str, dict[str, str]]:
    people: Any = read_json(PEOPLE_FILE, {})
    if not isinstance(people, dict):
        raise ValueError("people.json 必须是以 QQ 号为键的 JSON 对象")
    return people


def _save_people(people: dict[str, dict[str, str]]) -> None:
    atomic_write_json(PEOPLE_FILE, people)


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
            group_name = get_user_nickname(qq_number)
            profile = {
                "nickname": group_name or qq_number,
                "description": DEFAULT_DESCRIPTION,
                "nickname_source": "group" if group_name else "fallback",
            }
            people[qq_number] = profile
            changed = True
        elif (
            profile.get("nickname_source") == "fallback"
            or profile.get("nickname") == qq_number
        ):
            group_name = get_user_nickname(qq_number)
            if group_name:
                profile["nickname"] = group_name
                profile["nickname_source"] = "group"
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
        profile["nickname_source"] = "manual"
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


def validate_outgoing_messages(messages: list[OutgoingMessage]) -> list[dict[str, str]]:
    """在产生任何发送副作用前完成整个消息列表的校验。"""
    if not messages:
        raise ValueError("messages 列表不能为空")
    if len(messages) > MAX_OUTGOING_MESSAGES:
        raise ValueError(f"每次最多发送 {MAX_OUTGOING_MESSAGES} 条消息")

    normalised: list[dict[str, str]] = []
    for item in messages:
        content = str(item.get("message") or "").strip()
        if not content:
            raise ValueError("message 不能为空")
        if len(content) > MAX_OUTGOING_MESSAGE_CHARS:
            raise ValueError(f"每条 message 最多 {MAX_OUTGOING_MESSAGE_CHARS} 个字符")
        target = item.get("target")
        qq_number = "" if target is None else str(target).strip()
        if qq_number and not qq_number.isdigit():
            raise ValueError("target 必须是有效的数字 QQ 号")
        normalised.append({"message": content, "target": qq_number})
    return normalised


async def send_message(messages: list[OutgoingMessage]) -> list[dict[str, str]]:
    """向当前目标群发送消息。本工具在每个对话窗口内最多调用一次，但一次调用最多发送三条消息。每项的 message 必填且不超过 500 字；target 可省略，填写 QQ 号时会在消息开头 @ 对方。所有真正说给群友的话都必须通过本工具发送。"""
    normalised = validate_outgoing_messages(messages)

    bot = get_active_bot()
    group_id = get_target_group()
    if bot is None:
        raise RuntimeError("尚未收到目标群消息，无法确定要使用的 Bot")
    if group_id is None:
        raise RuntimeError("尚未设置目标群号")

    from nonebot.adapters.onebot.v11 import MessageSegment

    results: list[dict[str, str]] = []
    for item in normalised:
        content = item["message"]
        qq_number = item["target"]
        if qq_number:
            outbound = MessageSegment.at(int(qq_number)) + MessageSegment.text(f" {content}")
        else:
            outbound = MessageSegment.text(content)

        await bot.send_group_msg(group_id=group_id, message=outbound)
        record_sent_message(bot.self_id, content, qq_number or None)
        results.append({"message": content, "target": qq_number})

    return results


def editor_memory(text: str) -> dict[str, str | int]:
    """更新 Bot 自己的跨轮长期记忆。本工具在每个窗口最多调用一次；text 必须是完整 memory.md，建议使用“自我认知、群聊氛围、重要经历、长期计划、尚未解决的事情”五个标题。最多 12000 字；具体群友资料应使用 editor_user。"""
    if len(text) > MAX_MEMORY_CHARS:
        raise ValueError(f"memory 最多 {MAX_MEMORY_CHARS} 个字符")
    if MEMORY_FILE.exists():
        atomic_write_text(MEMORY_BACKUP_FILE, MEMORY_FILE.read_text(encoding="utf-8"))
    atomic_write_text(MEMORY_FILE, text.strip() + "\n")
    return {"status": "updated", "characters": len(text)}


def end_this_chat() -> None:
    """结束当前对话窗口，无需参数。决定不说话时直接调用；若已调用其他工具，应把它作为最后一个且单独的工具调用。结束后程序推进待处理游标，但保留滚动历史；只有出现新的群友消息才会创建下一窗口。"""
    raise EndThisChat


async def search_web(
    query: str,
) -> dict[str, Any]:
    """使用 DeepSeek 原生联网搜索核实最新或外部信息。同一窗口最多调用两次；query 必填且不超过 400 字。结果包含搜索总结与来源链接；引用搜索事实时应保留来源，并区分来源事实和自己的推测。"""
    query = query.strip()
    if not query:
        raise ValueError("query 不能为空")
    if len(query) > 400:
        raise ValueError("query 最多 400 个字符")

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("未设置 DEEPSEEK_API_KEY，联网搜索不可用")
    try:
        from anthropic import AsyncAnthropic
    except ImportError as exc:
        raise RuntimeError("请安装 anthropic 以启用 DeepSeek 原生联网搜索") from exc

    client = AsyncAnthropic(
        api_key=api_key,
        base_url="https://api.deepseek.com/anthropic",
        timeout=float(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "60")),
        max_retries=2,
    )
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                f"请联网搜索并核实以下问题：{query}\n"
                "请给出简洁的中文总结，并在相关陈述后保留来源 URL。"
            ),
        }
    ]
    try:
        response_payload: dict[str, Any] | None = None
        for _ in range(3):
            response = await client.messages.create(
                model="deepseek-v4-flash",
                max_tokens=1_500,
                messages=messages,
                tools=[
                    {
                        "type": "web_search_20250305",
                        "name": "web_search",
                        "max_uses": 2,
                    }
                ],
            )
            response_payload = response.model_dump()
            if response.stop_reason != "pause_turn":
                break
            messages.append({"role": "assistant", "content": response_payload["content"]})

        if response_payload is None:
            raise RuntimeError("DeepSeek 联网搜索没有返回结果")

        answer_parts: list[str] = []
        sources: list[dict[str, str]] = []
        seen_urls: set[str] = set()
        for block in response_payload.get("content", []):
            block_type = block.get("type")
            if block_type == "text" and block.get("text"):
                answer_parts.append(str(block["text"]))
                for citation in block.get("citations") or []:
                    url = str(citation.get("url", ""))
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        sources.append(
                            {"title": str(citation.get("title", "")), "url": url}
                        )
            elif block_type == "web_search_tool_result":
                for result in block.get("content") or []:
                    url = str(result.get("url", ""))
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        sources.append(
                            {"title": str(result.get("title", "")), "url": url}
                        )

        answer = "\n".join(answer_parts).strip()
        if not answer:
            raise RuntimeError("DeepSeek 联网搜索未生成可读总结")
        return {"query": query, "answer": answer, "sources": sources[:10]}
    finally:
        await client.close()
