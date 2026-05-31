"""
Shared local-LLM client for all Marquee agents.

Every agent runs inference through a locally-hosted Nemotron model exposed via
the Ollama / NIM OpenAI-compatible endpoint — no external API key required.

Endpoint, model, and key are read from the environment so a real NIM deployment
can be swapped in without code changes:
    NIM_BASE_URL  default http://localhost:11434/v1
    NIM_MODEL     default nemotron-3-super:latest
    NIM_API_KEY   default not-required-for-local
"""

from __future__ import annotations

import os

import httpx

NIM_BASE_URL = os.environ.get("NIM_BASE_URL", "http://localhost:11434/v1")
NIM_MODEL    = os.environ.get("NIM_MODEL",    "nemotron-mini:4b")
NIM_API_KEY  = os.environ.get("NIM_API_KEY",  "not-required-for-local")


def complete(
    prompt: str,
    system: str | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.3,
    timeout: float = 180.0,
) -> str:
    """
    Send a single-turn prompt to the local Nemotron model and return the
    assistant's text content.

    Nemotron is a reasoning model: it emits a separate `reasoning` field and
    keeps the final answer in `content`. We return only `content`, so callers
    parsing JSON see clean output. max_tokens is generous to leave room for the
    reasoning trace plus the answer.
    """
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    with httpx.Client(timeout=timeout) as client:
        r = client.post(
            f"{NIM_BASE_URL}/chat/completions",
            json={
                "model":       NIM_MODEL,
                "messages":    messages,
                "temperature": temperature,
                "max_tokens":  max_tokens,
                "keep_alive":  "30m",   # keep model resident between calls
            },
            headers={
                "Authorization": f"Bearer {NIM_API_KEY}",
                "Content-Type":  "application/json",
            },
        )
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"] or ""
