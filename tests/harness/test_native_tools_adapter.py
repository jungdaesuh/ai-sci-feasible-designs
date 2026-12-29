"""Tests for the native tool-calling adapter in ``harness.governor``.

``_llm_invoke_factory`` returns ``invoke(messages) -> str`` consumed by
``turn_loop.run_cycle``. For a :class:`SakanaFuguClient` it drives native
(schema-enforced) tool-calling and renders the resulting calls back into the
exact ``tool_call`` fence text that ``turn_loop.parse_tool_calls`` already
parses. These tests prove the round-trip and the degrade/passthrough paths
through that public parser, not through internal rendering details.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import httpx

from harness.decision_client import (
    DecisionClient,
    RateLimitedDecisionClient,
    SakanaFuguClient,
    ToolCallMessage,
    ToolCallResponse,
)
from harness.governor import _llm_invoke_factory
from harness.turn_loop import parse_tool_calls


def _function_name(entry: dict[str, object]) -> str:
    """Extract the tool name from one OpenAI function-tool schema entry."""
    function = entry["function"]
    assert isinstance(function, dict)
    name = function["name"]
    assert isinstance(name, str)
    return name


class _StubFugu(SakanaFuguClient):
    """A real-typed SakanaFuguClient whose native call is canned, never HTTP.

    Subclassing keeps ``isinstance(_, SakanaFuguClient)`` true (the adapter's
    selection gate) while letting the test record the tools/tool_choice the
    adapter forwards and return a fixed :class:`ToolCallResponse`.
    """

    def __init__(self, response: ToolCallResponse, *, delay_sec: float = 0.0) -> None:
        super().__init__(_http_client=MagicMock(spec=httpx.Client))
        self._response = response
        self._delay_sec = delay_sec
        self._active = 0
        self.max_active = 0
        self._lock = threading.Lock()
        self.last_tools: list[dict[str, object]] | None = None
        self.last_tool_choice: object | None = None
        self.last_log_label: str | None = None

    def invoke_with_tools(
        self,
        messages: list[dict],
        *,
        tools: list[dict[str, object]],
        instructions: str | None = None,
        tool_choice: str | dict[str, object] | None = None,
        log_label: str | None = None,
    ) -> ToolCallResponse:
        del messages, instructions
        with self._lock:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        time.sleep(self._delay_sec)
        with self._lock:
            self._active -= 1
        self.last_tools = tools
        self.last_tool_choice = tool_choice
        self.last_log_label = log_label
        return self._response


def _fugu_with_response(
    monkeypatch, response: ToolCallResponse, *, delay_sec: float = 0.0
) -> _StubFugu:
    """A SakanaFuguClient-typed stub whose native call returns ``response``."""
    monkeypatch.setenv("SAKANA_API_KEY", "test-key")
    return _StubFugu(response, delay_sec=delay_sec)


class _RecordingStub:
    """Minimal non-native DecisionClient that records plain ``invoke`` calls.

    Stands in for OpenAICodexClient / FileClient, which do not support native
    tools. Has no ``invoke_with_tools``, so the adapter must take the plain
    text path.
    """

    def __init__(self, reply: str) -> None:
        self._reply = reply
        self.invoked_with: list[tuple[list[dict], str | None]] = []

    def invoke(
        self,
        messages: list[dict],
        *,
        instructions: str | None = None,
        log_label: str | None = None,
    ) -> str:
        self.invoked_with.append((messages, log_label))
        return self._reply


class TestNativeToolAdapterRoundTrip:
    def test_two_native_calls_parse_back_to_matching_tool_calls(self, monkeypatch):
        response = ToolCallResponse(
            content="thinking",
            tool_calls=(
                ToolCallMessage(
                    id="call_1",
                    name="query_db",
                    arguments='{"sql": "SELECT 1"}',
                ),
                ToolCallMessage(
                    id="call_2",
                    name="write_candidate",
                    arguments='{"filename": "candidate_0.json", "boundary": {}}',
                ),
            ),
            total_tokens=42,
        )
        client = _fugu_with_response(monkeypatch, response)

        invoke = _llm_invoke_factory(
            client,
            cycle_id=3,
            log_label="leaf_0",
            alm_refine_enabled=False,
            eval_probe_enabled=True,
        )
        rendered = invoke([{"role": "user", "content": "go"}])

        assert rendered.total_tokens == 42
        parsed = parse_tool_calls(rendered.content, turn=1)
        names = [call.name for call in parsed]
        assert names == ["query_db", "write_candidate"]
        assert parsed[0].args == {"sql": "SELECT 1"}
        assert parsed[1].args == {
            "filename": "candidate_0.json",
            "boundary": {},
        }

    def test_adapter_keeps_rate_limit_for_rate_limited_sakana_client(self, monkeypatch):
        response = ToolCallResponse(
            content="",
            tool_calls=(
                ToolCallMessage(
                    id="call_1",
                    name="query_db",
                    arguments='{"sql": "SELECT 2"}',
                ),
            ),
            total_tokens=None,
        )
        inner = _fugu_with_response(monkeypatch, response, delay_sec=0.02)
        wrapped = RateLimitedDecisionClient(inner, max_concurrent=2)

        invoke = _llm_invoke_factory(
            wrapped,
            cycle_id=0,
            log_label="invoke",
            alm_refine_enabled=True,
            eval_probe_enabled=True,
        )

        with ThreadPoolExecutor(max_workers=6) as executor:
            rendered = tuple(
                executor.map(
                    lambda _: invoke([{"role": "user", "content": "go"}]),
                    range(6),
                )
            )

        assert all(output.content.startswith("```tool_call") for output in rendered)
        assert inner.max_active <= 2

    def test_alm_refine_flag_selects_tool_schema_surface(self, monkeypatch):
        client = _fugu_with_response(
            monkeypatch,
            ToolCallResponse(content="", tool_calls=(), total_tokens=None),
        )

        invoke = _llm_invoke_factory(
            client,
            cycle_id=0,
            log_label="invoke",
            alm_refine_enabled=True,
            eval_probe_enabled=True,
        )
        invoke([{"role": "user", "content": "go"}])

        assert client.last_tool_choice == "auto"
        assert client.last_tools is not None
        tool_names = {_function_name(entry) for entry in client.last_tools}
        assert "refine_with_alm_ngopt" in tool_names

    def test_alm_refine_disabled_omits_refine_tool(self, monkeypatch):
        client = _fugu_with_response(
            monkeypatch,
            ToolCallResponse(content="", tool_calls=(), total_tokens=None),
        )

        invoke = _llm_invoke_factory(
            client,
            cycle_id=0,
            log_label="invoke",
            alm_refine_enabled=False,
            eval_probe_enabled=True,
        )
        invoke([{"role": "user", "content": "go"}])

        assert client.last_tools is not None
        tool_names = {_function_name(entry) for entry in client.last_tools}
        assert "refine_with_alm_ngopt" not in tool_names


class TestNativeToolAdapterEdgeCases:
    def test_empty_tool_calls_returns_content_verbatim(self, monkeypatch):
        response = ToolCallResponse(
            content="no tools, just prose",
            tool_calls=(),
            total_tokens=None,
        )
        client = _fugu_with_response(monkeypatch, response)

        invoke = _llm_invoke_factory(
            client,
            cycle_id=0,
            log_label="invoke",
            alm_refine_enabled=False,
            eval_probe_enabled=True,
        )
        out = invoke([{"role": "user", "content": "go"}])

        assert out.content == "no tools, just prose"
        # No fence => parser yields no tool calls (turn-loop treats as terminal).
        assert parse_tool_calls(out.content, turn=0) == []

    def test_non_json_arguments_degrade_without_crash(self, monkeypatch):
        response = ToolCallResponse(
            content="",
            tool_calls=(
                ToolCallMessage(
                    id="call_1",
                    name="query_db",
                    arguments="not valid json {",
                ),
            ),
            total_tokens=None,
        )
        client = _fugu_with_response(monkeypatch, response)

        invoke = _llm_invoke_factory(
            client,
            cycle_id=0,
            log_label="invoke",
            alm_refine_enabled=False,
            eval_probe_enabled=True,
        )
        rendered = invoke([{"role": "user", "content": "go"}])
        parsed = parse_tool_calls(rendered.content, turn=2)

        assert len(parsed) == 1
        assert parsed[0].name == "query_db"
        assert parsed[0].args == {}

    def test_non_object_json_arguments_degrade_to_empty_args(self, monkeypatch):
        response = ToolCallResponse(
            content="",
            tool_calls=(
                ToolCallMessage(id="call_1", name="query_db", arguments="[1, 2, 3]"),
            ),
            total_tokens=None,
        )
        client = _fugu_with_response(monkeypatch, response)

        invoke = _llm_invoke_factory(
            client,
            cycle_id=0,
            log_label="invoke",
            alm_refine_enabled=False,
            eval_probe_enabled=True,
        )
        rendered = invoke([{"role": "user", "content": "go"}])
        parsed = parse_tool_calls(rendered.content, turn=0)

        assert parsed[0].name == "query_db"
        assert parsed[0].args == {}


class TestNonNativeClientPath:
    def test_non_sakana_client_uses_plain_invoke(self):
        stub = _RecordingStub(
            reply='```tool_call\n{"name": "query_db", "args": {}}\n```'
        )
        client: DecisionClient = stub

        invoke = _llm_invoke_factory(
            client,
            cycle_id=7,
            log_label="invoke",
            alm_refine_enabled=False,
            eval_probe_enabled=True,
        )
        messages = [{"role": "user", "content": "go"}]
        out = invoke(messages)

        # The adapter did NOT call invoke_with_tools (stub lacks it); it called
        # the plain text invoke exactly once with the cycle-stamped log label.
        assert len(stub.invoked_with) == 1
        assert stub.invoked_with[0][0] is messages
        assert stub.invoked_with[0][1] == "invoke_cycle_0007"
        assert out == stub._reply
