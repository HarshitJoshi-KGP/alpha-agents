"""LLM clients.

* MockLLM        : deterministic, offline. Used for tests and plumbing demos.
* AnthropicClient: real calls via the `anthropic` SDK   (tested against a local stub server, not the live API)
* OpenAIClient   : any OpenAI-compatible API (set OPENAI_BASE_URL), real calls via the `openai` SDK      (tested against a local stub server, not the live API)

All clients expose  complete(system, prompt, max_tokens) -> str.
"""

from __future__ import annotations

import json
import os
import re
from typing import Protocol

from .schema import score_to_rating


class LLMClient(Protocol):
    def complete(self, system: str, prompt: str, max_tokens: int = 700) -> str: ...


def extract_json(text: str):
    """Pull the first JSON object out of an LLM reply (handles ```json fences and chatter)."""
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        cand = m.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            return None
        cand = text[start : end + 1]
    try:
        obj = json.loads(cand)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


class AnthropicClient:
    def __init__(self, model: str | None = None, api_key: str | None = None):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install anthropic to use AnthropicClient") from e
        self.model = model or os.environ.get("ALPHAAGENTS_MODEL", "claude-sonnet-5-6")
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def complete(self, system: str, prompt: str, max_tokens: int = 700) -> str:  # pragma: no cover
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


class OpenAIClient:
    def __init__(self, model: str | None = None, api_key: str | None = None, base_url: str | None = None):
        try:
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install openai to use OpenAIClient") from e
        self.model = model or os.environ.get("ALPHAAGENTS_MODEL")
        if not self.model:
            raise ValueError("pass --model or set ALPHAAGENTS_MODEL for the OpenAI provider")
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"), base_url=base_url)

    def complete(self, system: str, prompt: str, max_tokens: int = 700) -> str:  # pragma: no cover
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""


_NUM = r"(-?\d+(?:\.\d+)?)"


class MockLLM:
    """Offline stand-in that follows the same prompt protocol as the real agents.

    It does NOT analyse anything: it echoes the quantitative pre-score (round 1) or
    moves a fraction of the way toward the peers' mean (revision rounds), so the
    debate / consensus plumbing can be exercised without an API key.
    """

    def __init__(self, pull: float = 0.35):
        self.pull = pull  # how strongly revisions move toward the peer mean

    @staticmethod
    def _find(pattern: str, text: str):
        m = re.search(pattern, text, re.M)
        return float(m.group(1)) if m else None

    def complete(self, system: str, prompt: str, max_tokens: int = 700) -> str:
        task = re.search(r"^TASK:\s*(\w+)", prompt, re.M)
        task = task.group(1) if task else "analysis"
        if task == "summary":
            final = re.search(r"^FINAL:\s*(.+)$", prompt, re.M)
            bullets = re.findall(r"^- .+$", prompt, re.M)[:2]
            return "[offline summary] " + (final.group(1) if final else "") + " " + " ".join(bullets)

        pre = self._find(rf"^PRE_SCORE:\s*{_NUM}", prompt) or 0.0
        if task == "revision":
            prev = self._find(rf"^PREVIOUS_SCORE:\s*{_NUM}", prompt)
            peer = self._find(rf"^PEER_MEAN:\s*{_NUM}", prompt)
            prev = pre if prev is None else prev
            score = prev if peer is None else (1 - self.pull) * prev + self.pull * peer
        else:
            score = pre
        score = max(-1.0, min(1.0, score))
        refs = [int(i) for i in re.findall(r"^\[(\d+)\]", prompt, re.M)][:2]
        facts = re.search(r"^FACTS:\s*(.+)$", prompt, re.M)
        return json.dumps(
            {
                "rating": score_to_rating(score),
                "score": round(score, 3),
                "confidence": round(0.5 + 0.5 * min(1.0, abs(score)), 3),
                "rationale": "[offline heuristic] " + (facts.group(1)[:200] if facts else "no facts"),
                "evidence": refs,
            }
        )


def make_client(provider: str = "mock", model: str | None = None) -> LLMClient:
    provider = provider.lower()
    if provider == "mock":
        return MockLLM()
    if provider == "anthropic":
        return AnthropicClient(model)
    if provider == "openai":
        return OpenAIClient(model)
    raise ValueError(f"unknown provider '{provider}' (use mock | anthropic | openai)")
