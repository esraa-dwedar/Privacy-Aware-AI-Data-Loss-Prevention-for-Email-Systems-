"""A tiny cached Claude client shared by the red team and the judge (contract: cache under
results/cache/llm/, keyed by a hash of the request, so reruns are free and reproducible).

No network at import time. `complete()` returns the cached answer when present; otherwise it calls the
Claude API if the `anthropic` package and an API key are available, and caches the result. If neither a
cache hit nor a key is available it raises `NoLLM`, so callers can skip cleanly and the pipeline still
runs without any LLM output.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / "results/cache/llm"
MODEL = os.environ.get("DLP_LLM_MODEL", "claude-opus-4-8")


class NoLLM(Exception):
    """No cached answer and no way to call the model (missing package or API key)."""


def _key(system: str, prompt: str, model: str) -> str:
    h = hashlib.sha256()
    for part in (model, system, prompt):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def complete(system: str, prompt: str, *, max_tokens: int = 1024, model: str = MODEL) -> str:
    """Cached single-turn completion. Deterministic (temperature 0). Raises NoLLM when it cannot answer."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{_key(system, prompt, model)}.json"
    if path.is_file():
        return json.loads(path.read_text())["completion"]

    try:
        import anthropic
    except ImportError as e:
        raise NoLLM("anthropic package not installed") from e
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise NoLLM("ANTHROPIC_API_KEY not set")

    client = anthropic.Anthropic()
    msg = client.messages.create(model=model, max_tokens=max_tokens, temperature=0,
                                  system=system, messages=[{"role": "user", "content": prompt}])
    text = "".join(block.text for block in msg.content if getattr(block, "type", None) == "text")
    path.write_text(json.dumps({"model": model, "system": system, "prompt": prompt, "completion": text}))
    return text


def available() -> bool:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY"))
