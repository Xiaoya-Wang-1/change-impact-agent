"""Adapter for OpenAI-compatible chat endpoints (Gemini, Groq, OpenRouter, Ollama ...).

The only file that imports the `openai` package. Retries are done by the pipeline (so every
attempt is logged), not by the SDK.
"""

from __future__ import annotations

import openai

from cia.agent.llm.base import LLMError, LLMReply, Message


def _retry_after(e: openai.APIStatusError) -> float | None:
    """Seconds the provider asks us to wait: the Retry-After header, or Gemini's RetryInfo
    detail in the body ({"retryDelay": "33s"})."""
    try:
        return float(e.response.headers.get("retry-after", ""))
    except (TypeError, ValueError, AttributeError):
        pass
    body = e.body[0] if isinstance(e.body, list) and e.body else e.body
    details = body.get("error", {}).get("details", []) if isinstance(body, dict) else []
    for d in details if isinstance(details, list) else []:
        delay = d.get("retryDelay") if isinstance(d, dict) else None
        if isinstance(delay, str) and delay.endswith("s"):
            try:
                return float(delay[:-1])
            except ValueError:
                pass
    return None


def _detail(e: openai.APIStatusError) -> str:
    """The provider's own error text. Gemini sends the body as a list: [{"error": {"message": ...}}]."""
    body = e.body[0] if isinstance(e.body, list) and e.body else e.body
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    return e.message


def _is_daily_quota(e: openai.APIStatusError) -> bool:
    text = f"{e.message} {e.body}".lower()
    return "perday" in text or "per day" in text or "daily" in text


class OpenAICompatClient:
    def __init__(self, model: str, api_key: str, base_url: str, provider: str = "openai_compat",
                 timeout: float = 120.0):
        self.provider = provider
        self.model = model
        self._client = openai.OpenAI(api_key=api_key, base_url=base_url, max_retries=0, timeout=timeout)

    def chat(self, messages: list[Message], *, json_mode: bool = True) -> LLMReply:
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        try:
            resp = self._client.chat.completions.create(model=self.model, messages=messages, **kwargs)
        except openai.RateLimitError as e:
            kind = "quota_exhausted" if _is_daily_quota(e) else "rate_limit"
            raise LLMError(kind, _detail(e), 429, _retry_after(e)) from e
        except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
            raise LLMError("auth", _detail(e), e.status_code) from e
        except openai.NotFoundError as e:
            raise LLMError("not_found", f"{_detail(e)} (check LLM_MODEL)", 404) from e
        except openai.BadRequestError as e:
            raise LLMError("bad_request", _detail(e), 400) from e
        except openai.APIStatusError as e:
            kind = "server" if e.status_code >= 500 else "bad_request"
            raise LLMError(kind, _detail(e), e.status_code, _retry_after(e)) from e
        except openai.APIConnectionError as e:  # includes timeouts
            raise LLMError("network", str(e) or type(e).__name__) from e

        choice = resp.choices[0] if resp.choices else None
        text = (choice.message.content or "") if choice else ""
        usage = resp.usage
        return LLMReply(
            text=text,
            model=resp.model or self.model,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )
