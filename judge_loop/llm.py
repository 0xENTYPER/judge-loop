"""Model access. The graph only ever sees `LLM.call_tool`, so tests and the demo can pass a function instead."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol


class LLM(Protocol):
    def call_tool(self, system: str, user: str, tool: dict[str, Any], max_tokens: int = 8000) -> dict[str, Any]:
        """The model answers by calling `tool`; returns the tool input."""


def ask_for_tool(client, model: str, system: str, user: str, tool: dict[str, Any], max_tokens: int) -> dict[str, Any]:
    """One structured answer from Claude: the tool input.

    The tool is offered, not forced. Current models think before answering, and several of them reject a forced
    tool choice, so the instruction to call the tool lives in the prompt. If the model answers in prose anyway it
    is asked once more, as a fresh request, so no earlier turn has to be replayed.
    """
    prompt = user
    for _ in range(2):
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,                      # thinking counts towards this, so it is generous
            system=f"{system}\n\nGive your answer by calling the `{tool['name']}` tool exactly once.",
            messages=[{"role": "user", "content": prompt}],
            tools=[tool],
        )
        for block in response.content:                  # the first block may be thinking: select by type
            if block.type == "tool_use" and block.name == tool["name"]:
                return dict(block.input)
        if response.stop_reason == "refusal":
            raise RuntimeError("the model declined this request")
        if response.stop_reason == "max_tokens":
            raise RuntimeError(f"the model ran out of output tokens before calling {tool['name']}; raise max_tokens")
        prompt = f"{user}\n\n(Reply only by calling the `{tool['name']}` tool.)"
    raise RuntimeError(f"the model did not call {tool['name']} (stop_reason={response.stop_reason})")


class Claude:
    def __init__(self, model: str):
        import anthropic

        self.model = model
        self.client = anthropic.Anthropic(max_retries=4)          # reads ANTHROPIC_API_KEY; retries 429 and 5xx itself

    def call_tool(self, system: str, user: str, tool: dict[str, Any], max_tokens: int = 8000) -> dict[str, Any]:
        return ask_for_tool(self.client, self.model, system, user, tool, max_tokens)


@dataclass
class Models:
    """One model per role. The judge should be at least as strong as the workers it grades."""

    planner: LLM
    worker: LLM
    judge: LLM

    @classmethod
    def from_env(cls) -> "Models":
        strong = os.environ.get("JUDGE_LOOP_STRONG_MODEL", "claude-sonnet-5-5")
        fast = os.environ.get("JUDGE_LOOP_FAST_MODEL", "claude-haiku-5-5")
        return cls(planner=Claude(strong), worker=Claude(fast), judge=Claude(strong))
