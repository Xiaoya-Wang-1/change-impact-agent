"""Scripted LLM for tests and offline development: no key, no network, no quota."""

from __future__ import annotations

import json
from collections.abc import Callable

from cia.agent.llm.base import LLMError, LLMReply, Message

Step = str | dict | LLMError | Callable[[list[Message]], str]


class FakeLLM:
    """Returns the scripted steps in order. A dict is sent as JSON; an LLMError is raised.

    After the script runs out it keeps returning the last step. `calls` records what was sent.
    """

    provider = "fake"

    def __init__(self, *steps: Step, model: str = "fake-model"):
        self.model = model
        self.steps = list(steps) or [{"risk_score": 70, "safer_plan": "", "disagreement_note": "",
                                      "explanation": "Fake LLM reply for offline testing; no AI was called."}]
        self.calls: list[list[Message]] = []

    def chat(self, messages: list[Message], *, json_mode: bool = True) -> LLMReply:
        self.calls.append([dict(m) for m in messages])
        step = self.steps[min(len(self.calls), len(self.steps)) - 1]
        if isinstance(step, LLMError):
            raise step
        if callable(step):
            step = step(messages)
        text = json.dumps(step) if isinstance(step, dict) else step
        return LLMReply(text=text, model=self.model, input_tokens=sum(len(m["content"]) for m in messages) // 4,
                        output_tokens=len(text) // 4)
