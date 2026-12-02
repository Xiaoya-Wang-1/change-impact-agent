"""Provider-neutral LLM interface. The pipeline only ever talks to this.

Only adapter files (openai_compat.py, later claude.py) import a provider SDK, so switching
provider means changing .env, not the agent code:

    LLM_PROVIDER=gemini         # Gemini through its OpenAI-compatible endpoint (GEMINI_API_KEY)
    LLM_PROVIDER=openai_compat  # any OpenAI-compatible server: LLM_BASE_URL + LLM_API_KEY
    LLM_MODEL=<exact model id>  # pinned, no "-latest" alias, so evaluation runs are comparable
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

from dotenv import load_dotenv

# Message = {"role": "system" | "user" | "assistant", "content": str}
Message = dict[str, str]


@dataclass
class LLMReply:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False


# kind -> retry it automatically?
ERROR_KINDS = {
    "rate_limit": True,  # 429, too many requests this minute
    "quota_exhausted": False,  # 429, daily quota used up: stop, mark the case incomplete
    "auth": False,  # 401 / 403: bad or missing key
    "not_found": False,  # 404: usually a wrong LLM_MODEL
    "bad_request": False,  # 400: a bug on our side
    "server": True,  # 5xx
    "network": True,  # timeout, connection refused, DNS
}


class LLMError(Exception):
    """A failed LLM call, classified so the pipeline knows whether to retry, stop or give up."""

    def __init__(self, kind: str, message: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        return ERROR_KINDS.get(self.kind, False)


class LLMClient(Protocol):
    provider: str
    model: str

    def chat(self, messages: list[Message], *, json_mode: bool = True) -> LLMReply:
        """Send the conversation, return the reply text. Raises LLMError."""
        ...


GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def from_env() -> LLMClient:
    """Build the client named in .env. Raises LLMError('auth') if the key is missing."""
    load_dotenv()
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    model = os.getenv("LLM_MODEL", "").strip()
    if not model:
        raise LLMError("bad_request", "LLM_MODEL is not set in .env (use an exact model id)")

    from cia.agent.llm.openai_compat import OpenAICompatClient

    if provider == "gemini":
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise LLMError("auth", "GEMINI_API_KEY is empty in .env")
        return OpenAICompatClient(model=model, api_key=key, base_url=GEMINI_OPENAI_URL, provider="gemini")
    if provider == "openai_compat":
        url = os.getenv("LLM_BASE_URL", "").strip()
        key = os.getenv("LLM_API_KEY", "").strip()
        if not url or not key:
            raise LLMError("auth", "set LLM_BASE_URL and LLM_API_KEY in .env")
        return OpenAICompatClient(model=model, api_key=key, base_url=url, provider="openai_compat")
    raise LLMError("bad_request", f"unknown LLM_PROVIDER {provider!r} (use gemini or openai_compat)")
