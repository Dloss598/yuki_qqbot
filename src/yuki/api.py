"""DeepSeek API 封装与 Python 工具调用执行器。"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import types
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints, is_typeddict


DEFAULT_MODEL = "deepseek-v4-flash"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
_client: Any | None = None


class DeepSeekError(RuntimeError):
    """DeepSeek 调用失败时抛出的异常。"""


class EndThisChat(Exception):
    """由工具触发，用于结束当前模型工具调用链。"""


def _annotation_schema(annotation: Any) -> dict[str, Any]:
    origin = get_origin(annotation)
    if annotation in (str, "str", inspect.Parameter.empty):
        return {"type": "string"}
    if annotation is Any:
        return {}
    if annotation in (int, "int"):
        return {"type": "integer"}
    if annotation in (float, "float"):
        return {"type": "number"}
    if annotation in (bool, "bool"):
        return {"type": "boolean"}
    if annotation is type(None):
        return {"type": "null"}
    if origin is Literal:
        values = list(get_args(annotation))
        schema = _annotation_schema(type(values[0])) if values else {}
        schema["enum"] = values
        return schema
    if origin in (list, tuple, set):
        arguments = get_args(annotation)
        item_type = arguments[0] if arguments else Any
        return {"type": "array", "items": _annotation_schema(item_type)}
    if origin is dict:
        arguments = get_args(annotation)
        value_type = arguments[1] if len(arguments) > 1 else Any
        return {"type": "object", "additionalProperties": _annotation_schema(value_type)}
    if origin in (Union, types.UnionType):
        return {"anyOf": [_annotation_schema(item) for item in get_args(annotation)]}
    if is_typeddict(annotation):
        hints = get_type_hints(annotation)
        required_keys = getattr(annotation, "__required_keys__", frozenset(hints))
        return {
            "type": "object",
            "properties": {name: _annotation_schema(value) for name, value in hints.items()},
            "required": [name for name in hints if name in required_keys],
            "additionalProperties": False,
        }
    return {"type": "string"}


def _tool_schema(function: Callable[..., Any]) -> dict[str, Any]:
    signature = inspect.signature(function)
    type_hints = get_type_hints(function)
    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, parameter in signature.parameters.items():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            raise TypeError(f"工具函数 {function.__name__} 不能使用 *args 或 **kwargs")
        properties[name] = _annotation_schema(type_hints.get(name, parameter.annotation))
        if parameter.default is inspect.Parameter.empty:
            required.append(name)

    return {
        "type": "function",
        "function": {
            "name": function.__name__,
            "description": inspect.getdoc(function) or f"调用 {function.__name__}",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _normalise_tools(
    tools: Mapping[str, Callable[..., Any]] | Iterable[Callable[..., Any]] | None,
) -> tuple[dict[str, Callable[..., Any]], list[dict[str, Any]]]:
    if tools is None:
        return {}, []
    functions = dict(tools) if isinstance(tools, Mapping) else {tool.__name__: tool for tool in tools}
    for name, function in functions.items():
        if not callable(function):
            raise TypeError(f"工具 {name!r} 不是可调用函数")
    return functions, [_tool_schema(function) for function in functions.values()]


def _get_client() -> Any:
    global _client
    if _client is not None:
        return _client
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise DeepSeekError("未设置环境变量 DEEPSEEK_API_KEY")
    try:
        from openai import AsyncOpenAI
    except ImportError as exc:
        raise DeepSeekError("请安装 openai：pip install openai") from exc

    timeout = float(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "60"))
    _client = AsyncOpenAI(
        api_key=api_key,
        base_url=DEEPSEEK_BASE_URL,
        timeout=timeout,
        max_retries=2,
    )
    return _client


async def close_deepseek_client() -> None:
    global _client
    if _client is not None:
        await _client.close()
        _client = None


async def call_deepseek(
    system_prompt: str,
    prompt: str,
    tools: Mapping[str, Callable[..., Any]] | Iterable[Callable[..., Any]] | None = None,
    *,
    model: str = DEFAULT_MODEL,
    max_tool_rounds: int = 24,
    require_end_this_chat: bool = False,
) -> str:
    """维持一个 DeepSeek 工具窗口，直到正常文本返回或 end_this_chat 被调用。"""
    functions, tool_definitions = _normalise_tools(tools)
    client = _get_client()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    try:
        for _ in range(max_tool_rounds):
            request: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "max_tokens": int(os.getenv("DEEPSEEK_MAX_TOKENS", "2048")),
            }
            if tool_definitions:
                request["tools"] = tool_definitions
                request["tool_choice"] = "required" if require_end_this_chat else "auto"

            response = await client.chat.completions.create(**request)
            message = response.choices[0].message
            if not message.tool_calls:
                if not require_end_this_chat:
                    return message.content or ""
                messages.append(message.model_dump(exclude_none=True))
                messages.append(
                    {"role": "user", "content": "请通过工具完成本窗口，并最终单独调用 end_this_chat。"}
                )
                continue

            messages.append(message.model_dump(exclude_none=True))
            tool_names = [call.function.name for call in message.tool_calls]
            if "end_this_chat" in tool_names and len(tool_names) > 1:
                error = {"error": "end_this_chat 必须单独调用，本批工具均未执行"}
                for tool_call in message.tool_calls:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps(error, ensure_ascii=False),
                        }
                    )
                continue

            for tool_call in message.tool_calls:
                name = tool_call.function.name
                function = functions.get(name)
                if function is None:
                    result: Any = {"error": f"未提供工具函数 {name!r}"}
                else:
                    try:
                        arguments = json.loads(tool_call.function.arguments or "{}")
                        if not isinstance(arguments, dict):
                            raise TypeError("工具参数必须是 JSON 对象")
                        result = function(**arguments)
                        if inspect.isawaitable(result):
                            result = await result
                    except EndThisChat:
                        raise
                    except Exception as exc:
                        result = {"error": f"{type(exc).__name__}: {exc}"}

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result, ensure_ascii=False, default=str),
                    }
                )

        raise DeepSeekError(f"工具调用超过最大轮数 ({max_tool_rounds})")
    except (DeepSeekError, EndThisChat):
        raise
    except Exception as exc:
        raise DeepSeekError(f"DeepSeek 请求失败: {exc}") from exc


def call_deepseek_sync(*args: Any, **kwargs: Any) -> str:
    """call_deepseek 的同步版本，只适用于当前没有运行事件循环的代码。"""
    return asyncio.run(call_deepseek(*args, **kwargs))
