"""The Claude wrapper, tested against a stand-in for the SDK client."""
from types import SimpleNamespace as NS

import pytest

from judge_loop.llm import ask_for_tool

TOOL = {"name": "rank", "description": "d", "input_schema": {"type": "object", "properties": {}}}


class FakeClient:
    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []
        self.messages = NS(create=self._create)

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def reply(*blocks, stop="tool_use"):
    return NS(content=list(blocks), stop_reason=stop)


THINK = NS(type="thinking", thinking="", signature="s")
CALL = NS(type="tool_use", name="rank", input={"order": [2, 1]})
TEXT = NS(type="text", text="Here is my ranking: 2, 1")


def test_reads_the_tool_call_that_follows_a_thinking_block():
    client = FakeClient(reply(THINK, CALL))
    assert ask_for_tool(client, "m", "sys", "user", TOOL, 100) == {"order": [2, 1]}
    request = client.requests[0]
    assert "tool_choice" not in request and "temperature" not in request      # offered, never forced
    assert "calling the `rank` tool" in request["system"]
    assert request["messages"] == [{"role": "user", "content": "user"}]


def test_asks_once_more_when_the_model_answers_in_prose():
    client = FakeClient(reply(TEXT, stop="end_turn"), reply(CALL))
    assert ask_for_tool(client, "m", "sys", "user", TOOL, 100) == {"order": [2, 1]}
    second = client.requests[1]["messages"]
    assert len(second) == 1 and second[0]["role"] == "user" and "Reply only by calling" in second[0]["content"]


def test_gives_up_after_two_prose_answers():
    with pytest.raises(RuntimeError, match="did not call rank"):
        ask_for_tool(FakeClient(reply(TEXT, stop="end_turn"), reply(TEXT, stop="end_turn")), "m", "s", "u", TOOL, 100)


def test_a_refusal_and_a_cut_off_answer_are_reported_as_such():
    with pytest.raises(RuntimeError, match="declined"):
        ask_for_tool(FakeClient(reply(stop="refusal")), "m", "s", "u", TOOL, 100)
    with pytest.raises(RuntimeError, match="ran out of output tokens"):
        ask_for_tool(FakeClient(reply(THINK, stop="max_tokens")), "m", "s", "u", TOOL, 100)
