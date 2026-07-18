"""DeepSeek API 封装，支持系统提示词、普通提示词和 Python 工具函数。"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import types
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Union, get_args, get_origin, get_type_hints, is_typeddict


DEFAULT_MODEL = "deepseek-chat"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"


class DeepSeekError(RuntimeError):
    """DeepSeek 调用失败时抛出的异常。"""


class EndThisChat(Exception):
    """由工具触发，用于立即结束当前的模型工具调用链。"""


def _annotation_schema(annotation: Any) -> dict[str, Any]:
    """将常用 Python 类型注解转换为 JSON Schema。"""
    origin = get_origin(annotation)
    if annotation in (str, "str", inspect.Parameter.empty, Any):
        return {"type": "string"}
    if annotation in (int, "int"):
        return {"type": "integer"}
    if annotation in (float, "float"):
        return {"type": "number"}
    if annotation in (bool, "bool"):
        return {"type": "boolean"}
    if annotation is type(None):
        return {"type": "null"}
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
    """根据 Python 函数签名生成 DeepSeek function calling schema。"""
    signature = inspect.signature(function)
    type_hints = get_type_hints(function)
    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, parameter in signature.parameters.items():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            raise TypeError(f"工具函数 {function.__name__} 不能使用 *args 或 **kwargs")

        annotation = type_hints.get(name, parameter.annotation)
        properties[name] = _annotation_schema(annotation)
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


async def call_deepseek(
    system_prompt: str,
    prompt: str,
    tools: Mapping[str, Callable[..., Any]] | Iterable[Callable[..., Any]] | None = None,
    *,
    model: str = DEFAULT_MODEL,
    max_tool_rounds: int = 32,
    require_end_this_chat: bool = False,
) -> str:
    """调用 DeepSeek 并返回最终文本；模型需要时会自动执行传入的工具函数。

    环境变量 ``DEEPSEEK_API_KEY`` 必须存在。工具函数的名称、签名和 docstring
    会作为 function calling 定义发送给模型；同步和异步函数都可以使用。
    """
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise DeepSeekError("未设置环境变量 DEEPSEEK_API_KEY")

    try:
        from openai import AsyncOpenAI
    except ImportError as exc:
        raise DeepSeekError("请安装 openai：pip install openai") from exc

    functions, tool_definitions = _normalise_tools(tools)
    client = AsyncOpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    try:
        for round_index in range(max_tool_rounds):
            request: dict[str, Any] = {"model": model, "messages": messages}
            if tool_definitions:
                request["tools"] = tool_definitions
            response = await client.chat.completions.create(**request)
            message = response.choices[0].message

            if not message.tool_calls:
                if not require_end_this_chat:
                    return message.content or ""
                messages.append(message.model_dump(exclude_none=True))
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "当前对话窗口只能通过工具完成。请继续调用需要的工具；"
                            "完成后必须单独调用 end_this_chat。"
                        ),
                    }
                )
                continue

            messages.append(message.model_dump(exclude_none=True))
            for tool_call in message.tool_calls:
                name = tool_call.function.name
                function = functions.get(name)
                if function is None:
                    result: Any = {"error": f"未提供工具函数 {name!r}"}
                else:
                    try:
                        arguments = json.loads(tool_call.function.arguments or "{}")
                        result = function(**arguments)
                        if inspect.isawaitable(result):
                            result = await result
                    except EndThisChat:
                        raise
                    except Exception as exc:  # 将工具异常交给模型决定如何处理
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
    finally:
        await client.close()


def call_deepseek_sync(*args: Any, **kwargs: Any) -> str:
    """``call_deepseek`` 的同步版本，适合非 async 代码。"""
    return asyncio.run(call_deepseek(*args, **kwargs))
