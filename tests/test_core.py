from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, TypedDict


def _install_nonebot_stubs() -> None:
    try:
        import nonebot  # noqa: F401
        return
    except ImportError:
        pass

    class Matcher:
        def handle(self):
            return lambda function: function

    class Driver:
        config = SimpleNamespace(target_group_id=123456)

        def on_startup(self, function):
            return function

        def on_shutdown(self, function):
            return function

    nonebot = types.ModuleType("nonebot")
    nonebot.on_message = lambda: Matcher()
    nonebot.get_driver = lambda: Driver()
    nonebot.get_bots = lambda: {}
    nonebot.logger = SimpleNamespace(
        info=lambda *args: None,
        error=lambda *args: None,
        exception=lambda *args: None,
    )
    sys.modules["nonebot"] = nonebot
    sys.modules["nonebot.adapters"] = types.ModuleType("nonebot.adapters")
    sys.modules["nonebot.adapters.onebot"] = types.ModuleType("nonebot.adapters.onebot")
    v11 = types.ModuleType("nonebot.adapters.onebot.v11")
    v11.Bot = type("Bot", (), {})
    v11.Event = type("Event", (), {})
    v11.GroupMessageEvent = type("GroupMessageEvent", (), {})
    v11.MessageSegment = type("MessageSegment", (), {})
    sys.modules["nonebot.adapters.onebot.v11"] = v11


_install_nonebot_stubs()

from src.yuki import api, app, message, storage, tool, window  # noqa: E402


class RequiredMessage(TypedDict):
    message: str


class OutgoingMessage(RequiredMessage, total=False):
    target: int | str | None


class StorageAndSchemaTests(unittest.TestCase):
    def test_atomic_json_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "value.json"
            storage.atomic_write_json(path, {"中文": [1, 2, 3]})
            self.assertEqual(storage.read_json(path, {}), {"中文": [1, 2, 3]})

    def test_nested_tool_schema(self) -> None:
        def sample(
            messages: list[OutgoingMessage],
            topic: Literal["general", "news"] = "general",
        ) -> None:
            pass

        schema = api._tool_schema(sample)["function"]["parameters"]
        item = schema["properties"]["messages"]["items"]
        self.assertEqual(item["required"], ["message"])
        self.assertIn("target", item["properties"])
        self.assertEqual(schema["properties"]["topic"]["enum"], ["general", "news"])


class MessageStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.old_file = message.CHAT_STATE_FILE
        message.CHAT_STATE_FILE = Path(self.temporary.name) / "chat.json"
        message.chat_history.clear()
        message._message_sequence = 0
        message._processed_through = 0

    def tearDown(self) -> None:
        message.CHAT_STATE_FILE = self.old_file
        self.temporary.cleanup()

    def test_history_and_pending_cursor_are_separate(self) -> None:
        message._append_message(
            user_id=10001,
            nickname="A",
            message="hello",
            timestamp=1,
            is_self=False,
            source="event",
            segments=[{"type": "text", "text": "hello"}],
        )
        first_id = message.chat_history[-1]["record_id"]
        message.mark_processed_through(first_id)
        message.record_sent_message(999, "reply")

        self.assertEqual(len(message.get_context_messages()), 2)
        self.assertEqual(message.get_pending_human_messages(), [])

        message._append_message(
            user_id=10002,
            nickname="B",
            message="new",
            timestamp=2,
            is_self=False,
            source="event",
            segments=[{"type": "text", "text": "new"}],
        )
        self.assertEqual([item["message"] for item in message.get_pending_human_messages()], ["new"])


class WindowToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_permissions_and_send_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            old_window_file = window.WINDOW_FILE
            window.WINDOW_FILE = Path(directory) / "window.json"
            state = window.ConversationWindow.create("prompt", 1)

            original_search = app.search_user
            original_edit = app.editor_user
            original_send = app.send_message
            original_validate = app.validate_outgoing_messages
            original_latest = app.latest_bot_message_time
            calls = {"send": 0}

            app.search_user = lambda ids: {
                str(value): {"nickname": "n", "description": "d"} for value in ids
            }
            app.editor_user = lambda user_id, nickname="", description="": {
                "user_id": str(user_id),
                "nickname": nickname,
                "description": description,
            }
            app.validate_outgoing_messages = lambda values: [
                {"message": str(values[0]["message"]), "target": ""}
            ]

            async def fake_send(values):
                calls["send"] += 1
                return [{"message": str(values[0]["message"]), "target": ""}]

            app.send_message = fake_send
            app.latest_bot_message_time = lambda: None
            try:
                search, edit, send = app._build_window_tools(state)[:3]
                with self.assertRaises(PermissionError):
                    edit(10001, description="x")
                search([10001])
                edit(10001, description="x")
                expected = await send([{"message": "hello"}])
                self.assertEqual(await send([{"message": "hello"}]), expected)
                self.assertEqual(calls["send"], 1)
                with self.assertRaises(PermissionError):
                    await send([{"message": "different"}])
            finally:
                app.search_user = original_search
                app.editor_user = original_edit
                app.send_message = original_send
                app.validate_outgoing_messages = original_validate
                app.latest_bot_message_time = original_latest
                window.WINDOW_FILE = old_window_file


class ApiControlFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_end_tool_must_be_called_alone(self) -> None:
        calls = {"side_effect": 0}

        def side_effect() -> dict[str, bool]:
            calls["side_effect"] += 1
            return {"ok": True}

        def end_this_chat() -> None:
            raise api.EndThisChat

        def tool_call(call_id: str, name: str):
            return SimpleNamespace(
                id=call_id,
                function=SimpleNamespace(name=name, arguments="{}"),
            )

        class FakeMessage:
            content = None

            def __init__(self, tool_calls):
                self.tool_calls = tool_calls

            def model_dump(self, exclude_none=True):
                return {"role": "assistant", "tool_calls": []}

        class FakeCompletions:
            def __init__(self):
                self.requests = []
                self.responses = [
                    FakeMessage(
                        [
                            tool_call("1", "side_effect"),
                            tool_call("2", "end_this_chat"),
                        ]
                    ),
                    FakeMessage([tool_call("3", "end_this_chat")]),
                ]

            async def create(self, **request):
                self.requests.append(request)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=self.responses.pop(0))]
                )

        completions = FakeCompletions()
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        old_client = api._client
        api._client = fake_client
        try:
            with self.assertRaises(api.EndThisChat):
                await api.call_deepseek(
                    "system",
                    "prompt",
                    [side_effect, end_this_chat],
                    require_end_this_chat=True,
                )
            self.assertEqual(calls["side_effect"], 0)
            self.assertEqual(completions.requests[0]["tool_choice"], "required")
        finally:
            api._client = old_client


class NativeSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_deepseek_native_search_parsing(self) -> None:
        class FakeResponse:
            stop_reason = "end_turn"

            def model_dump(self):
                return {
                    "content": [
                        {
                            "type": "web_search_tool_result",
                            "content": [
                                {"title": "Source", "url": "https://example.com"}
                            ],
                        },
                        {"type": "text", "text": "结论 https://example.com"},
                    ]
                }

        class FakeMessages:
            async def create(self, **kwargs):
                self.request = kwargs
                return FakeResponse()

        class FakeAnthropic:
            def __init__(self, **kwargs):
                self.messages = FakeMessages()

            async def close(self):
                pass

        fake_module = types.ModuleType("anthropic")
        fake_module.AsyncAnthropic = FakeAnthropic
        old_module = sys.modules.get("anthropic")
        old_key = os.environ.get("DEEPSEEK_API_KEY")
        sys.modules["anthropic"] = fake_module
        os.environ["DEEPSEEK_API_KEY"] = "test-key"
        try:
            result = await tool.search_web("测试问题")
            self.assertEqual(result["answer"], "结论 https://example.com")
            self.assertEqual(result["sources"][0]["url"], "https://example.com")
        finally:
            if old_module is None:
                sys.modules.pop("anthropic", None)
            else:
                sys.modules["anthropic"] = old_module
            if old_key is None:
                os.environ.pop("DEEPSEEK_API_KEY", None)
            else:
                os.environ["DEEPSEEK_API_KEY"] = old_key


if __name__ == "__main__":
    unittest.main()
