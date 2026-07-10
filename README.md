# AI Debate Demo

Two AI models contest any proposition you type, in a formal
three-speech-per-side format with rebuttals. The debaters run on any
**OpenAI-compatible chat completions endpoint** (e.g. your local AI server).

> Why not Claude? A Claude Pro subscription covers claude.ai and Claude Code
> but does **not** include Anthropic API access, which needs separately
> purchased console credits. An `AnthropicDebater` backend exists in
> `debaters.py` and activates if you ever set `ANTHROPIC_API_KEY`.

## Setup

```sh
pip install -r requirements.txt
cp .env.example .env    # then fill in OPENAI_BASE_URL (and key/model if needed)
uvicorn app:app --port 8710
```

Open http://localhost:8710, type a proposition (e.g. *"That implementing a
universal basic income should be a priority for the Australian government"*),
pick a model for each side (the dropdowns list whatever your endpoint serves —
pitting two different models against each other works well), and press
**Begin debate**.

Tick **Research the topic first** to give each side a web-search prep pass
(DuckDuckGo, no API key needed) before their opening speeches — each model
distils the results into its own prep notes, shown in collapsible panels.

Reasoning models (Qwen3, DeepSeek-R1, ...) emit chain-of-thought before each
speech. It is always kept out of the speech text and out of the opponent's
context; with **Show model thinking in the margin** ticked (default) it
streams into a margin column beside the speech, so the audience can watch
each debater "prepare" before it delivers.

## Extras

- `/?aff=<spec>&neg=<spec>` URL parameters pre-select backends, e.g.
  `/?aff=mock:&neg=mock:` runs an offline mock debate for testing the UI
  without touching any model.
- To add another backend, implement a `Debater` subclass in `debaters.py` and
  register it in `make_debater()` — the engine and UI need no changes.
- Speech length/tone are tuned in `SYSTEM_TEMPLATE` in `engine.py`.
