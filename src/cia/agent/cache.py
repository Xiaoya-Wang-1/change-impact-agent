"""Cache of successful LLM replies, so re-running a case doesn't spend quota.

    data/llm_cache/<provider>/<model>/<sha256 of the request>.json

Only replies that passed validation are stored (failures are never cached, or a bad reply
would be replayed forever). Each file keeps the full request too: it is the record of
exactly what was sent to the LLM. Separate folders per model, so switching model never
reuses another model's answers.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from cia.agent.llm.base import LLMReply, Message

DEFAULT_DIR = Path("data/llm_cache")


def _safe(name: str) -> str:
    return re.sub(r"[^\w.-]", "_", name) or "_"


class LLMCache:
    def __init__(self, root: str | Path = DEFAULT_DIR, enabled: bool = True):
        self.root = Path(root)
        self.enabled = enabled

    def key(self, provider: str, model: str, messages: list[Message], json_mode: bool) -> str:
        payload = json.dumps({"provider": provider, "model": model, "messages": messages, "json": json_mode},
                             sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def path(self, provider: str, model: str, key: str) -> Path:
        return self.root / _safe(provider) / _safe(model) / f"{key}.json"

    def get(self, provider: str, model: str, messages: list[Message], json_mode: bool = True) -> LLMReply | None:
        if not self.enabled:
            return None
        p = self.path(provider, model, self.key(provider, model, messages, json_mode))
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None  # a damaged file is treated as a miss
        return LLMReply(text=data["response"], model=data.get("served_by", model),
                        input_tokens=data.get("input_tokens", 0), output_tokens=data.get("output_tokens", 0),
                        cached=True)

    def put(self, provider: str, model: str, messages: list[Message], reply: LLMReply,
            json_mode: bool = True) -> Path | None:
        if not self.enabled:
            return None
        key = self.key(provider, model, messages, json_mode)
        p = self.path(provider, model, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "provider": provider, "model": model, "served_by": reply.model, "key": key,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "request": messages, "response": reply.text,
            "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
        }
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)  # atomic: never leave a half-written cache file
        return p
