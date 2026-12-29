"""The guide adapter elicits graded beliefs without blocking its caller."""

from __future__ import annotations

import asyncio
import threading

import pytest

from harness.guide_client import CodexGuideLLM


class _ScriptedClient:
    def __init__(self, response: str) -> None:
        self.response = response
        self.thread_id: int | None = None
        self.messages: list[dict] = []
        self.log_label: str | None = None

    def invoke(
        self,
        messages: list[dict],
        *,
        instructions: str | None = None,
        log_label: str | None = None,
    ) -> str:
        self.thread_id = threading.get_ident()
        self.messages = messages
        self.log_label = log_label
        return self.response


def test_adapter_parses_graded_answer_and_invokes_off_event_loop() -> None:
    client = _ScriptedClient("The evidence changes my estimate.\n\n`10-50%`")
    guide = CodexGuideLLM(client, log_label="surprise-test")
    event_loop_thread = threading.get_ident()

    assert asyncio.run(guide.feasibility_bucket("Evidence: 2 of 8 feasible")) == "10_50"
    assert client.thread_id != event_loop_thread
    assert client.log_label == "surprise-test"
    assert client.messages == [
        {
            "role": "user",
            "content": (
                "Evidence: 2 of 8 feasible"
                "\n\nReply with exactly one option: <10%, 10-50%, or >50%."
            ),
        }
    ]


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("<10%", "lt_10"),
        (">50%.", "gt_50"),
        ("With evidence:\n**>50%**", "gt_50"),
        ("<<10%>", "lt_10"),
        ("Reasoning complete.\n**<<10%>**", "lt_10"),
    ],
)
def test_adapter_preserves_inequality(response: str, expected: str) -> None:
    guide = CodexGuideLLM(_ScriptedClient(response))
    assert asyncio.run(guide.feasibility_bucket("Estimate feasible yield")) == expected


@pytest.mark.parametrize(
    "response", ["yes", "<50%", ">10%", "10%", "50%", "<50%>", "<>10%>"]
)
def test_adapter_rejects_invalid_bucket(response: str) -> None:
    guide = CodexGuideLLM(_ScriptedClient(response))
    with pytest.raises(ValueError, match="guide LLM must answer with one of"):
        asyncio.run(guide.feasibility_bucket("Estimate feasible yield"))
