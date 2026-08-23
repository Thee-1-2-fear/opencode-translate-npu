"""
lemonade_translate_tool.py

Wraps FastFlowLM/Translategemma-4B-Instruct-NPU2 (served locally through Lemonade
Server's FLM/NPU backend) as a set of Python "tool calls" that an agent
(opencode, a custom agent loop, LangChain, etc.) can invoke.

Requirements on the machine running this (your Yoga 7 / Ryzen AI 7 445 box):
    - Lemonade Server installed and running (lemonade-server serve / lemond),
      with the FastFlowLM NPU backend installed.
    - NPU driver + FLM backend set up (you've already done Ollama/Lemonade/FLM setup).
    - `pip install requests`

Quick start:
    python lemonade_translate_tool.py setup                 # registers + pulls + loads the model
    python lemonade_translate_tool.py translate "Hola mundo" es en
    python lemonade_translate_tool.py serve-check            # just checks server/model health

As a library:
    from lemonade_translate_tool import TOOLS, call_tool, LemonadeClient

    result = call_tool("translate_text", {
        "text": "V nejhorsim pripade i k prasknuti cocky.",
        "source_lang": "cs",
        "target_lang": "en",
    })
    print(result["translation"])

Notes on the model:
    - HF repo: FastFlowLM/Translategemma-4B-Instruct-NPU2, a q4nx-converted
      TranslateGemma 4B checkpoint meant to be served through FLM's `flm serve`
      backend inside Lemonade (recipe="flm").
    - The upstream (non-NPU) TranslateGemma has an opinionated HF chat template
      that wants messages[0].content == [{"type": "text"|"image",
      "source_lang_code": ..., "target_lang_code": ..., "text"|"url": ...}].
      Lemonade's OpenAI-compatible /api/v1/chat/completions endpoint does not
      implement that custom schema -- it only understands plain string content
      or the standard OpenAI text/image_url content-part list. So this wrapper
      builds a plain instruction prompt that encodes the same source/target
      language pair, which is what actually gets sent over the wire.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Optional

import requests

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

# Lemonade's OpenAI-compatible base URL. Confirmed from the user's own
# opencode.json provider entry (v10.1+ default port is 13305, not the older
# 8000). Override with the LEMONADE_BASE_URL env var if this ever changes.
BASE_URL = os.environ.get("LEMONADE_BASE_URL", "http://127.0.0.1:13305/v1")

# Name Lemonade will register the FLM/NPU checkpoint under once pulled.
# This is a NEW, distinct registration -- deliberately not reusing
# "translategemma-4B" from the user's opencode.json, since that name is
# already taken by a different (GGUF, non-NPU) build of TranslateGemma.
# Custom/user-pulled models get a "user." prefix in Lemonade's API.
MODEL_NAME = os.environ.get("LEMONADE_TRANSLATE_MODEL", "user.TranslateGemma-4B-NPU")

# The Hugging Face checkpoint to pull. If Lemonade can't resolve the bare repo
# to a single file, append the specific file, e.g. ":model.q4nx"
# (see FLM_MODEL_CHECKPOINT env override below).
CHECKPOINT = os.environ.get(
    "FLM_MODEL_CHECKPOINT", "FastFlowLM/Translategemma-4B-Instruct-NPU2"
)

RECIPE = "flm"  # tells Lemonade to route this model through the FastFlowLM/NPU backend

REQUEST_TIMEOUT = 120  # seconds; first load / long translations on NPU can be slow


# --------------------------------------------------------------------------
# Low-level Lemonade client
# --------------------------------------------------------------------------


class LemonadeError(RuntimeError):
    """Raised for any Lemonade Server / FLM backend failure."""


class LemonadeClient:
    def __init__(self, base_url: str = BASE_URL, timeout: int = REQUEST_TIMEOUT):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    # -- health / discovery -------------------------------------------------

    def health(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/health", timeout=5)
            return r.ok
        except requests.RequestException:
            return False

    def list_models(self) -> list[dict]:
        r = self.session.get(f"{self.base_url}/models", timeout=self.timeout)
        r.raise_for_status()
        return r.json().get("data", [])

    def is_registered(self, model_name: str = MODEL_NAME) -> bool:
        try:
            return any(m.get("id") == model_name for m in self.list_models())
        except LemonadeError:
            return False

    # -- model lifecycle ------------------------------------------------

    def pull_model(
        self,
        model_name: str = MODEL_NAME,
        checkpoint: str = CHECKPOINT,
        recipe: str = RECIPE,
        labels: Optional[list[str]] = None,
    ) -> dict:
        """Register + download the model (idempotent; safe to re-run)."""
        payload = {
            "model_name": model_name,
            "recipe": recipe,
            "checkpoint": checkpoint,
        }
        if labels:
            payload["labels"] = labels
        r = self.session.post(
            f"{self.base_url}/pull", json=payload, timeout=max(self.timeout, 600)
        )
        if not r.ok:
            raise LemonadeError(f"pull failed ({r.status_code}): {r.text}")
        return r.json() if r.text else {}

    def load_model(self, model_name: str = MODEL_NAME, **recipe_options) -> dict:
        """Explicitly load the model onto the NPU (otherwise it lazy-loads on
        first chat request, which just makes your first translate() call slow)."""
        payload = {"model_name": model_name}
        payload.update(recipe_options)
        r = self.session.post(
            f"{self.base_url}/load", json=payload, timeout=max(self.timeout, 300)
        )
        if not r.ok:
            raise LemonadeError(f"load failed ({r.status_code}): {r.text}")
        return r.json() if r.text else {}

    def ensure_ready(self, model_name: str = MODEL_NAME) -> None:
        if not self.health():
            raise LemonadeError(
                f"Lemonade Server not reachable at {self.base_url}. "
                "Is `lemonade-server serve` / the lemond service running?"
            )
        if not self.is_registered(model_name):
            self.pull_model(model_name)
        self.load_model(model_name)

    # -- inference --------------------------------------------------------

    def chat(
        self,
        messages: list[dict],
        model: str = MODEL_NAME,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        r = self.session.post(
            f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout
        )
        if not r.ok:
            raise LemonadeError(f"chat/completions failed ({r.status_code}): {r.text}")
        data = r.json()
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError) as exc:
            raise LemonadeError(f"unexpected response shape: {data}") from exc


# --------------------------------------------------------------------------
# Translation helpers
# --------------------------------------------------------------------------

_client = LemonadeClient()

# Common ISO 639-1 codes TranslateGemma supports (subset, non-exhaustive) --
# used only for a light sanity check, not enforced strictly.
_KNOWN_LANG_HINT = {
    "en", "es", "fr", "de", "it", "pt", "nl", "pl", "ru", "uk", "tr",
    "ar", "he", "hi", "bn", "zh", "ja", "ko", "vi", "th", "id", "cs",
    "sv", "da", "no", "fi", "el", "ro", "hu", "sk", "bg", "hr", "sr",
}


def _build_prompt(text: str, source_lang: str, target_lang: str) -> str:
    src = source_lang.strip()
    tgt = target_lang.strip()
    return (
        f"Translate the following text from {src} to {tgt}. "
        f"Return only the translation, with no explanation, notes, or quotes.\n\n"
        f"{text}"
    )


def translate_text(
    text: str,
    source_lang: str,
    target_lang: str,
    client: Optional[LemonadeClient] = None,
) -> dict:
    """Translate `text` from `source_lang` to `target_lang` using the NPU model.

    Language codes are ISO 639-1 (e.g. "en", "es"), optionally regionalized
    ("en-US", "pt-BR").
    """
    client = client or _client
    client.ensure_ready()
    prompt = _build_prompt(text, source_lang, target_lang)
    messages = [{"role": "user", "content": prompt}]
    translation = client.chat(messages)
    return {
        "translation": translation,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "model": MODEL_NAME,
    }


def translate_image(
    image_url: str,
    source_lang: str,
    target_lang: str,
    client: Optional[LemonadeClient] = None,
) -> dict:
    """Extract text from an image and translate it. EXPERIMENTAL: depends on
    whether this particular NPU2/q4nx quantization retained the vision tower
    and whether the FLM backend surfaces image_url content parts. If it
    fails, fall back to OCR-ing the image yourself and calling translate_text.
    """
    client = client or _client
    client.ensure_ready()
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"Read the text in this image and translate it from "
                        f"{source_lang} to {target_lang}. Return only the translation."
                    ),
                },
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        }
    ]
    translation = client.chat(messages)
    return {
        "translation": translation,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "model": MODEL_NAME,
    }


# --------------------------------------------------------------------------
# Tool-call schema (OpenAI / Anthropic-style function tools)
# --------------------------------------------------------------------------
# This schema shape (name/description/parameters as JSON Schema) is accepted
# as-is by opencode, the OpenAI Chat Completions `tools` param, LiteLLM, and
# (wrapped one level, under "input_schema") the Anthropic Messages API.

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "translate_text",
            "description": (
                "Translate a piece of text between languages using a local "
                "TranslateGemma model running on the AMD Ryzen AI NPU via "
                "Lemonade Server / FastFlowLM. Use this instead of guessing "
                "a translation yourself when accuracy matters."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to translate."},
                    "source_lang": {
                        "type": "string",
                        "description": "ISO 639-1 source language code, e.g. 'es', 'en-US'.",
                    },
                    "target_lang": {
                        "type": "string",
                        "description": "ISO 639-1 target language code, e.g. 'en', 'pt-BR'.",
                    },
                },
                "required": ["text", "source_lang", "target_lang"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "translate_image",
            "description": (
                "Experimental: read text out of an image (a photo of a sign, "
                "menu, document, etc.) and translate it, using the local NPU "
                "TranslateGemma model. May fail if the NPU2 build doesn't "
                "support the vision tower -- caller should fall back to OCR "
                "plus translate_text on error."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "image_url": {
                        "type": "string",
                        "description": "URL or base64 data URL of the image.",
                    },
                    "source_lang": {"type": "string"},
                    "target_lang": {"type": "string"},
                },
                "required": ["image_url", "source_lang", "target_lang"],
            },
        },
    },
]

_DISPATCH = {
    "translate_text": lambda args: translate_text(**args),
    "translate_image": lambda args: translate_image(**args),
}


def call_tool(name: str, arguments: dict) -> dict:
    """Dispatch a tool call by name, as an agent runtime would.

    Returns a dict on success, or {"error": "..."} on failure -- agent loops
    generally want a tool result either way rather than a raised exception.
    """
    fn = _DISPATCH.get(name)
    if fn is None:
        return {"error": f"unknown tool '{name}'"}
    try:
        return fn(arguments)
    except LemonadeError as exc:
        return {"error": str(exc)}
    except TypeError as exc:
        return {"error": f"bad arguments for '{name}': {exc}"}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _cmd_setup(args: argparse.Namespace) -> None:
    client = LemonadeClient()
    if not client.health():
        print(f"ERROR: Lemonade Server not reachable at {client.base_url}", file=sys.stderr)
        sys.exit(1)
    print(f"Registering + pulling {CHECKPOINT} as {MODEL_NAME} (recipe={RECIPE}) ...")
    client.pull_model()
    print("Loading onto NPU ...")
    t0 = time.time()
    client.load_model()
    print(f"Loaded in {time.time() - t0:.1f}s. Model is ready: {MODEL_NAME}")


def _cmd_serve_check(args: argparse.Namespace) -> None:
    client = LemonadeClient()
    print(f"base_url        : {client.base_url}")
    print(f"server healthy  : {client.health()}")
    print(f"model registered: {client.is_registered()}")


def _cmd_translate(args: argparse.Namespace) -> None:
    result = translate_text(args.text, args.source_lang, args.target_lang)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("setup", help="Register, pull, and load the model on Lemonade.")
    sub.add_parser("serve-check", help="Check Lemonade Server + model registration status.")

    p_t = sub.add_parser("translate", help="Translate text via the CLI.")
    p_t.add_argument("text")
    p_t.add_argument("source_lang")
    p_t.add_argument("target_lang")

    args = parser.parse_args()
    {
        "setup": _cmd_setup,
        "serve-check": _cmd_serve_check,
        "translate": _cmd_translate,
    }[args.command](args)


if __name__ == "__main__":
    main()
