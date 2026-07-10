"""Model adapters for debate participants.

Each Debater holds its own conversation history so its rebuttals target what
the opponent actually said. The abstract interface is the seam for plugging in
other backends later (e.g. an OpenAI-compatible endpoint) without touching the
engine or the UI.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Iterator

import anthropic

import config
from config import ConfigError

# Reasoning models (DeepSeek-R1, Qwen3, ...) emit chain-of-thought inline as
# <think>...</think> before the real answer. Split it onto a separate channel:
# it can be shown in the page margin, but must not appear in the speech text
# nor be fed to the opponent as if it were part of the speech.
_OPEN_TAGS = ("<think>", "<thinking>")
_CLOSE_TAGS = ("</think>", "</thinking>")
_THINK_BLOCK_RE = re.compile(
    r"<think(?:ing)?>.*?(?:</think(?:ing)?>|\Z)\s*", re.DOTALL
)


def strip_think(text: str) -> str:
    """Remove <think>/<thinking> blocks from a complete (non-streamed) text."""
    return _THINK_BLOCK_RE.sub("", text).strip()


class _ThinkSplitter:
    """Streaming splitter routing <think>...</think> content onto a separate
    channel; tags may be split across chunks. feed() and flush() return
    (speech_text, think_text) pairs."""

    def __init__(self):
        self._buf = ""
        self._inside = False
        self._emitted = False

    def _first_tag(self, tags: tuple[str, ...]) -> tuple[int, str | None]:
        idx, found = -1, None
        for tag in tags:
            i = self._buf.find(tag)
            if i != -1 and (idx == -1 or i < idx):
                idx, found = i, tag
        return idx, found

    def _partial_tail(self, tags: tuple[str, ...]) -> int:
        """Length of the longest buffer suffix that could begin one of tags."""
        longest = max(len(t) for t in tags) - 1
        for n in range(min(len(self._buf), longest), 0, -1):
            tail = self._buf[-n:]
            if any(t.startswith(tail) for t in tags):
                return n
        return 0

    def _emit(self, text: str) -> str:
        if not self._emitted:
            text = text.lstrip()  # no blank lines atop the speech
        if text:
            self._emitted = True
        return text

    def feed(self, chunk: str) -> tuple[str, str]:
        self._buf += chunk
        speech: list[str] = []
        think: list[str] = []
        while True:
            if self._inside:
                idx, tag = self._first_tag(_CLOSE_TAGS)
                if idx == -1:
                    keep = self._partial_tail(_CLOSE_TAGS)
                    cut = len(self._buf) - keep
                    think.append(self._buf[:cut])
                    self._buf = self._buf[cut:]
                    return "".join(speech), "".join(think)
                think.append(self._buf[:idx])
                self._buf = self._buf[idx + len(tag):]
                self._inside = False
            else:
                idx, tag = self._first_tag(_OPEN_TAGS)
                if idx == -1:
                    keep = self._partial_tail(_OPEN_TAGS)
                    cut = len(self._buf) - keep
                    speech.append(self._emit(self._buf[:cut]))
                    self._buf = self._buf[cut:]
                    return "".join(speech), "".join(think)
                speech.append(self._emit(self._buf[:idx]))
                self._buf = self._buf[idx + len(tag):]
                self._inside = True

    def flush(self) -> tuple[str, str]:
        # An unclosed think block stays thinking; otherwise the held-back
        # tail was a false alarm — it's literal speech text.
        speech, think = ("", self._buf) if self._inside else (self._emit(self._buf), "")
        self._buf = ""
        return speech, think


def web_research(proposition: str, side: str) -> str | None:
    """Provider-agnostic web search (DuckDuckGo via ddgs; no API key).

    Returns raw result lines, or None if search is unavailable/empty.
    """
    stance = "arguments for" if side == "affirmative" else "arguments against"
    queries = [proposition, f"{proposition} {stance} evidence statistics"]
    lines: list[str] = []
    try:
        from ddgs import DDGS

        with DDGS() as search:
            for query in queries:
                for r in search.text(query, max_results=4):
                    lines.append(f"- {r['title']}: {r['body']} ({r['href']})")
    except Exception:
        return None
    # dedupe, preserving order
    return "\n".join(dict.fromkeys(lines)) or None


class Debater(ABC):
    def __init__(self, side: str, system: str, display_name: str):
        self.side = side  # "affirmative" | "negative"
        self.base_system = system
        self.display_name = display_name
        self.prep_notes: str | None = None
        self.messages: list[dict] = []

    @property
    def system(self) -> str:
        if self.prep_notes:
            return (
                f"{self.base_system}\n\n"
                f"Your research prep notes (use these facts and sources where "
                f"they strengthen your case):\n{self.prep_notes}"
            )
        return self.base_system

    def add_opponent_speech(self, label: str, text: str) -> None:
        self.messages.append(
            {"role": "user", "content": f"[{label} — your opponent's speech]\n\n{text}"}
        )

    @abstractmethod
    def speak(self, instruction: str) -> Iterator[tuple[str, str]]:
        """Stream ("speech", text) / ("thinking", text) pairs; append the
        speech (never the thinking) to history when complete."""

    def complete(self, prompt: str) -> str:
        """One-off completion outside the debate history (used by research)."""
        raise NotImplementedError

    def research(self, proposition: str) -> str | None:
        """Pre-debate research pass: web search, then the debater's own model
        distils the results into prep notes. Returns None if unavailable."""
        raw = web_research(proposition, self.side)
        if not raw:
            return None
        prompt = (
            f"You are preparing to debate the {self.side} side of the proposition: "
            f'"{proposition}". Below are web search results. Distil the relevant '
            f"ones into concise prep notes: dot points with the fact, why it helps "
            f"your side (or must be rebutted), and the source URL. Ignore "
            f"irrelevant results. Notes only — not a speech.\n\n{raw}"
        )
        try:
            notes = self.complete(prompt)
        except NotImplementedError:
            return raw  # backend has no one-off completion; use raw snippets
        return (notes or "").strip() or None


class AnthropicDebater(Debater):
    def __init__(self, side: str, system: str, model: str = "claude-sonnet-5"):
        pretty = {"claude-sonnet-5": "Claude Sonnet 5", "claude-opus-4-8": "Claude Opus 4.8"}
        super().__init__(side, system, pretty.get(model, model))
        self.model = model
        self.client = anthropic.Anthropic()

    def speak(self, instruction: str) -> Iterator[tuple[str, str]]:
        self.messages.append({"role": "user", "content": instruction})
        with self.client.messages.stream(
            model=self.model,
            max_tokens=8000,
            system=self.system,
            messages=self.messages,
        ) as stream:
            for text in stream.text_stream:
                yield ("speech", text)
            final = stream.get_final_message()
        speech = "".join(b.text for b in final.content if b.type == "text")
        self.messages.append({"role": "assistant", "content": speech})

    def research(self, proposition: str) -> str | None:
        prompt = (
            f"You are preparing to debate the {self.side} side of the proposition: "
            f'"{proposition}". Search the web for current facts, statistics, and '
            f"expert positions that support your side (and the strongest points you "
            f"will need to rebut). Then write concise prep notes: dot points with "
            f"the fact, why it helps, and the source. Notes only — not a speech."
        )
        messages: list[dict] = [{"role": "user", "content": prompt}]
        tools = [{"type": "web_search_20260209", "name": "web_search", "max_uses": 5}]
        while True:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4000,
                tools=tools,
                messages=messages,
            )
            if response.stop_reason == "pause_turn":
                # Server-side search loop hit its iteration limit; resume.
                messages.append({"role": "assistant", "content": response.content})
                continue
            break
        notes = "\n".join(b.text for b in response.content if b.type == "text")
        return notes.strip() or None


class OpenAICompatibleDebater(Debater):
    """Any OpenAI-compatible chat completions endpoint (e.g. a local AI server).

    Configured via OPENAI_BASE_URL / OPENAI_API_KEY (env or debate/.env).
    """

    def __init__(self, side: str, system: str, model: str):
        base_url = config.openai_base_url()
        if not base_url:
            raise ConfigError(
                "OPENAI_BASE_URL is not set. Put your endpoint's base URL (e.g. "
                "http://host:8000/v1) in debate/.env or the environment and "
                "restart the server."
            )
        if not model:
            raise ConfigError(
                "No model specified. Set OPENAI_MODEL in debate/.env or pick a "
                "model in the page."
            )
        super().__init__(side, system, model)
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=config.openai_api_key())

    def _api_messages(self) -> list[dict]:
        # Prepend the system prompt and merge consecutive same-role turns —
        # some local chat templates reject non-alternating user messages.
        merged: list[dict] = [{"role": "system", "content": self.system}]
        for m in self.messages:
            if merged[-1]["role"] == m["role"]:
                merged[-1]["content"] += "\n\n" + m["content"]
            else:
                merged.append(dict(m))
        return merged

    def speak(self, instruction: str) -> Iterator[tuple[str, str]]:
        self.messages.append({"role": "user", "content": instruction})
        stream = self.client.chat.completions.create(
            model=self.model, messages=self._api_messages(), stream=True
        )
        splitter = _ThinkSplitter()
        parts: list[str] = []
        try:
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                # Some servers (e.g. vLLM with a reasoning parser) put thinking
                # in a separate delta field instead of inline <think> tags.
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    yield ("thinking", reasoning)
                if delta.content:
                    speech, think = splitter.feed(delta.content)
                    if think:
                        yield ("thinking", think)
                    if speech:
                        parts.append(speech)
                        yield ("speech", speech)
        finally:
            # Runs on cancellation too (GeneratorExit): abort the HTTP stream
            # so the endpoint stops generating instead of finishing the speech.
            stream.close()
        speech, think = splitter.flush()
        if think:
            yield ("thinking", think)
        if speech:
            parts.append(speech)
            yield ("speech", speech)
        self.messages.append({"role": "assistant", "content": "".join(parts)})

    def complete(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}]
        )
        return strip_think(response.choices[0].message.content or "")


def list_openai_models() -> list[str]:
    """Model ids available on the configured OpenAI-compatible endpoint."""
    base_url = config.openai_base_url()
    if not base_url:
        return []
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=config.openai_api_key())
    return [m.id for m in client.models.list()]


class MockDebater(Debater):
    """Offline backend for testing the pipeline without API credentials."""

    def __init__(self, side: str, system: str):
        super().__init__(side, system, "Mock Debater")
        self._speech_no = 0

    def speak(self, instruction: str) -> Iterator[tuple[str, str]]:
        import time

        self._speech_no += 1
        self.messages.append({"role": "user", "content": instruction})
        thinking = (
            f"Mock thinking before speech {self._speech_no}: weighing arguments, "
            f"planning rebuttal structure, choosing a case line. " * 2
        )
        for word in thinking.split(" "):
            yield ("thinking", word + " ")
            time.sleep(0.01)
        opponent_said = sum(1 for m in self.messages if "opponent's speech" in str(m.get("content", "")))
        text = (
            f"Mock speech {self._speech_no} for the {self.side}. "
            f"I have received {opponent_said} opponent speech(es) so far, and my "
            f"instruction begins: \"{instruction[:60]}...\". "
            + "This sentence pads the speech out so streaming is visible. " * 3
        )
        for word in text.split(" "):
            yield ("speech", word + " ")
            time.sleep(0.02)
        self.messages.append({"role": "assistant", "content": text})

    def research(self, proposition: str) -> str | None:
        return f"- Mock prep note about \"{proposition}\" (source: example.com)"


def make_debater(spec: str, side: str, system: str) -> Debater:
    """Build a debater from a spec like "anthropic:claude-sonnet-5".

    Add new backends here (e.g. "openai:<base_url>|<model>") — the engine and
    UI only ever see the Debater interface.
    """
    provider, _, model = spec.partition(":")
    if provider == "openai":
        return OpenAICompatibleDebater(side, system, model or config.default_model() or "")
    if provider == "anthropic":
        return AnthropicDebater(side, system, model or "claude-sonnet-5")
    if provider == "mock":
        return MockDebater(side, system)
    raise ValueError(f"Unknown debater backend: {spec!r}")
