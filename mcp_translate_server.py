"""
mcp_translate_server.py

Exposes lemonade_translate_tool.py's translate_text / translate_image as an
MCP (Model Context Protocol) server over stdio, so any MCP-capable agent
(opencode, Claude Code, Cursor, etc.) can call it as a normal tool.

Install:
    pip install mcp requests

Run it standalone to sanity-check it starts:
    python mcp_translate_server.py
    (it will sit there waiting for an MCP client on stdin/stdout -- Ctrl+C to quit)

Wire it into opencode by adding this to opencode.json (global:
~/.config/opencode/opencode.json, or project-local .opencode.json):

    {
      "$schema": "https://opencode.ai/config.json",
      "mcp": {
        "translate-npu": {
          "type": "local",
          "command": ["python", "/absolute/path/to/mcp_translate_server.py"],
          "enabled": true
        }
      }
    }

Then restart opencode. The model will see three new tools --
translate-npu_translate_text, translate-npu_translate_image, and
translate-npu_status -- and can call them on its own; you don't need to
invoke them by name, though you can nudge it in a prompt ("use the
translate-npu tool for this") or in AGENTS.md if it's being shy about
reaching for them.
"""

from mcp.server.fastmcp import FastMCP

from lemonade_translate_tool import (
    LemonadeClient,
    LemonadeError,
    translate_image as _translate_image,
    translate_text as _translate_text,
)

mcp = FastMCP(
    name="translate-npu",
    instructions=(
        "Local translation via a TranslateGemma model running on the AMD "
        "Ryzen AI NPU through Lemonade Server. Prefer this over translating "
        "text yourself when the user asks for a translation, since it's a "
        "model specialized for the task and runs entirely offline."
    ),
)


@mcp.tool()
def translate_text(text: str, source_lang: str, target_lang: str) -> str:
    """Translate text between languages using the local NPU TranslateGemma model.

    Args:
        text: The text to translate.
        source_lang: ISO 639-1 source language code (e.g. "es", "en-US").
        target_lang: ISO 639-1 target language code (e.g. "en", "pt-BR").
    """
    try:
        result = _translate_text(text, source_lang, target_lang)
    except LemonadeError as exc:
        return f"ERROR: {exc}"
    except Exception as exc:  # network drops, timeouts, etc. -- never crash the tool call
        return f"ERROR: unexpected failure calling Lemonade: {exc}"
    return result["translation"]


@mcp.tool()
def translate_image(image_url: str, source_lang: str, target_lang: str) -> str:
    """Read text out of an image and translate it (experimental).

    Args:
        image_url: URL or base64 data URL of the image containing text.
        source_lang: ISO 639-1 source language code.
        target_lang: ISO 639-1 target language code.
    """
    try:
        result = _translate_image(image_url, source_lang, target_lang)
    except LemonadeError as exc:
        return f"ERROR: {exc}"
    except Exception as exc:  # network drops, timeouts, etc. -- never crash the tool call
        return f"ERROR: unexpected failure calling Lemonade: {exc}"
    return result["translation"]


@mcp.tool()
def status() -> str:
    """Check whether Lemonade Server is reachable and the translation model is loaded."""
    try:
        client = LemonadeClient()
        healthy = client.health()
        registered = client.is_registered() if healthy else False
        return f"server_reachable={healthy} model_registered={registered} base_url={client.base_url}"
    except Exception as exc:
        return f"ERROR: unexpected failure checking status: {exc}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
