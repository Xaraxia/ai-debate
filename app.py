"""FastAPI server: serves the debate page and streams debates over SSE."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import anthropic
import openai
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, StreamingResponse

import config
from config import ConfigError
from debaters import list_openai_models
from engine import run_debate

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="AI Debate Demo")

# debate_id -> cancellation flag for debates currently streaming
_cancel_events: dict[str, threading.Event] = {}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/models")
def models():
    """Model options for the UI dropdowns."""
    if not config.openai_base_url():
        return {
            "options": [{"spec": "mock:", "label": "Mock debater (no endpoint configured)"}],
            "error": "OPENAI_BASE_URL is not set — add your endpoint to debate/.env.",
        }
    try:
        options = [
            {"spec": f"openai:{m}", "label": m} for m in list_openai_models()
        ]
    except Exception as e:
        return {"options": [], "error": f"Could not list models from the endpoint: {e}"}
    if not options:
        return {"options": [], "error": "The endpoint reported no models."}
    return {"options": options, "error": None}


@app.post("/stop")
def stop(debate_id: str):
    cancel = _cancel_events.get(debate_id)
    if cancel:
        cancel.set()
    return {"stopping": cancel is not None}


@app.get("/debate")
def debate(
    proposition: str = Query(..., min_length=3),
    research: bool = False,
    aff_model: str = "openai:",
    neg_model: str = "openai:",
    debate_id: str = "",
):
    def sse() -> "iter[str]":
        cancel = threading.Event()
        if debate_id:
            _cancel_events[debate_id] = cancel
        gen = None
        try:
            aff = _resolve_spec(aff_model)
            neg = _resolve_spec(neg_model)
            gen = run_debate(proposition, aff, neg, research)
            for event in gen:
                if cancel.is_set():
                    yield f"data: {json.dumps({'type': 'stopped'})}\n\n"
                    break
                yield f"data: {json.dumps(event)}\n\n"
        except ConfigError as e:
            yield _err(str(e))
        except anthropic.AuthenticationError:
            yield _err(
                "Anthropic authentication failed. Set ANTHROPIC_API_KEY (or run "
                "'ant auth login') and restart the server."
            )
        except anthropic.APIConnectionError:
            yield _err("Could not reach the Anthropic API. Check your network connection.")
        except anthropic.APIStatusError as e:
            yield _err(f"Anthropic API error ({e.status_code}): {e.message}")
        except openai.APIConnectionError:
            yield _err(
                f"Could not reach the OpenAI-compatible endpoint at "
                f"{config.openai_base_url()}. Is your AI server running?"
            )
        except openai.OpenAIError as e:
            yield _err(f"Endpoint error: {e}")
        except TypeError as e:
            # The SDK raises TypeError at request time when no credentials resolve.
            if "authentication" in str(e).lower():
                yield _err(
                    "No Anthropic credentials found. Set the ANTHROPIC_API_KEY "
                    "environment variable and restart the server."
                )
            else:
                yield _err(f"Unexpected error: {e}")
        except Exception as e:  # surface anything else in the UI rather than dying silently
            yield _err(f"Unexpected error: {e}")
        finally:
            if debate_id:
                _cancel_events.pop(debate_id, None)
            if gen is not None:
                # Unwinds the engine and debater generators; their finally
                # blocks abort any in-flight model request.
                gen.close()

    return StreamingResponse(
        sse(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _resolve_spec(spec: str) -> str:
    """Fill in a default model for a bare "openai:" spec."""
    if spec == "openai:" and not config.default_model():
        try:
            available = list_openai_models()
        except Exception:
            available = []
        if available:
            return f"openai:{available[0]}"
    return spec


def _err(text: str) -> str:
    return f"data: {json.dumps({'type': 'error', 'text': text})}\n\n"
