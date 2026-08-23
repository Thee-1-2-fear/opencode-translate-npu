# translate-npu — Local Translation MCP Tool for opencode

Runs `FastFlowLM/Translategemma-4B-Instruct-NPU2` on the AMD Ryzen AI XDNA2
NPU via Lemonade Server, and exposes it to opencode as an MCP tool for local,
offline translation between English and Mandarin (or other language pairs
supported by TranslateGemma).

The coding agent can invoke the tool to translate incoming requests into
Mandarin, reason about them in that language, and translate responses back to
English — all without leaving your network or paying cloud translation APIs.
Ideal for multilingual workflows, privacy-sensitive environments, or just
keeping your inference local end-to-end.

## Files

| File | Purpose |
|---|---|
| `lemonade_translate_tool.py` | Core translator: talks to Lemonade's REST API to register/load the TranslateGemma model and send translation requests. Also usable standalone or from any custom agent loop via `TOOLS` + `call_tool()`. |
| `mcp_translate_server.py` | MCP stdio server wrapping the translator (`translate_text`, `translate_image`, `status`). This is what opencode discovers and connects to. |
| `AGENTS.md` | Standing instructions for the opencode agent: when to use the tool, chunking strategy for 16k-context limits, error handling. Place in `.opencode/` or `~/.config/opencode/`. |
| `README.md` | This file. Setup and troubleshooting guide. |

## What you need

- **Lemonade Server** (v10.0+) installed and running with the FastFlowLM/NPU
  backend enabled. This is your local inference gateway.
  - Linux: see [Lemonade on Linux](https://lemonade-server.ai/flm_npu_linux.html)
  - Windows: download from [Lemonade releases](https://github.com/lemonade-sdk/lemonade/releases)
  - Verify it's running: `curl http://127.0.0.1:13305/api/v1/health` (port may differ; check `lemonade-server status`)
- **AMD Ryzen AI NPU** (XDNA2 generation or later; includes Ryzen AI 300/400
  series, Strix, Strix Halo). Older Ryzen AI 7000/8000 (XDNA1) is not
  supported by FastFlowLM.
- **opencode** installed and working with at least one model configured.
  - Get it: https://opencode.ai
- **Python 3.10+**
- An internet connection for the initial model download from Hugging Face
  (subsequent runs are fully offline).

## Step 1 — Install Python dependencies

```bash
pip install requests mcp
```

**Environment variables** — set these if your Lemonade setup differs from the
defaults baked into the code (which assume port 13305 on localhost):

```bash
export LEMONADE_BASE_URL="http://127.0.0.1:13305/v1"           # your Lemonade Server endpoint
export LEMONADE_TRANSLATE_MODEL="user.TranslateGemma-4B-NPU"   # model name (can be anything; avoids collisions)
export FLM_MODEL_CHECKPOINT="FastFlowLM/Translategemma-4B-Instruct-NPU2"  # HF repo (unlikely to need changing)
```

On **Windows (PowerShell)**:
```powershell
$env:LEMONADE_BASE_URL = "http://127.0.0.1:13305/v1"
$env:LEMONADE_TRANSLATE_MODEL = "user.TranslateGemma-4B-NPU"
$env:FLM_MODEL_CHECKPOINT = "FastFlowLM/Translategemma-4B-Instruct-NPU2"
```

Or set them once in your shell profile / `.bashrc` / PowerShell profile so
they persist across sessions.

## Step 2 — Set up the model in Lemonade

**First, verify Lemonade is running and reachable:**

```bash
python lemonade_translate_tool.py serve-check
```

Expected output (address may differ):
```
base_url        : http://127.0.0.1:13305/v1
server healthy  : True
model registered: False
```

If `server healthy: False`, start Lemonade Server before continuing (see Prerequisites).

**Register and download the TranslateGemma model** (do this once; it's idempotent):

```bash
python lemonade_translate_tool.py setup
```

This tells Lemonade to fetch the model from Hugging Face, register it as
`user.TranslateGemma-4B-NPU`, and load it onto the NPU. **First run will take
a while** — the model is several GB. Subsequent runs re-use the downloaded copy.

If the pull fails (e.g. HF repo URL issue), you may need to add the explicit
file suffix to `FLM_MODEL_CHECKPOINT`:
```bash
export FLM_MODEL_CHECKPOINT="FastFlowLM/Translategemma-4B-Instruct-NPU2:model.q4nx"
python lemonade_translate_tool.py setup
```

**Verify the model is ready:**

```bash
python lemonade_translate_tool.py serve-check
```

This time you should see `model registered: True`.

**Test with a real translation:**

```bash
python lemonade_translate_tool.py translate "Good morning" en zh
```

You should get back the Mandarin translation. If you get an error, check the
[Troubleshooting](#troubleshooting) section below.

## Step 3 — Test the MCP server standalone

Start it directly to verify it boots without crashing:

```bash
python mcp_translate_server.py
```

It should hang silently (waiting for stdio input from an MCP client). That's
correct. Press Ctrl+C to exit.

**Optional but recommended:** Use the official MCP inspector to verify the
server exposes the right tools and can call them:

```bash
npx -y @modelcontextprotocol/inspector python mcp_translate_server.py
```

In the inspector UI:
1. You should see three tools listed: `translate_text`, `translate_image`, `status`.
2. Call `status` — it should return `server_reachable=True model_registered=True`.
3. Try `translate_text` with `text="hello"`, `source_lang="en"`, `target_lang="zh"` — you should get back a Mandarin translation.

If any of these fail, debug before moving to Step 4 (it's easier to troubleshoot
here than through opencode's tool-discovery layer).

## Step 4 — Wire the MCP tool into opencode.json

Add an `mcp` block to your opencode config (global `~/.config/opencode/opencode.json`
or project-local `.opencode/opencode.json`). Use the **absolute path** to
`mcp_translate_server.py` and the Python interpreter where you installed the
dependencies:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  // ... rest of your opencode.json ...
  "mcp": {
    "translate-npu": {
      "type": "local",
      "command": ["python", "/absolute/path/to/mcp_translate_server.py"],
      "environment": {
        "LEMONADE_BASE_URL": "http://127.0.0.1:13305/v1",
        "LEMONADE_TRANSLATE_MODEL": "user.TranslateGemma-4B-NPU"
      },
      "enabled": true
    }
  }
}
```

**Path tips:**
- On **Linux/macOS:** use `python3` (or `/usr/bin/python3`, or wherever your
  venv's `python` binary is).
- On **Windows:** use `python` (or the full path like `C:\Users\you\venv\Scripts\python.exe`).
- If unsure of the path, run `which python` (Linux/macOS) or `where python`
  (Windows) in the terminal where your dependencies are installed.

**What does this do:**
- opencode will launch `mcp_translate_server.py` as a subprocess when it
  starts.
- The `environment` block passes Lemonade's address and model name to the
  server without relying on your shell's env vars — it works the same whether
  opencode is started from a terminal, GUI, or IDE extension.
- The tools `translate_text`, `translate_image`, and `status` become available
  to your agent alongside opencode's built-in tools.

**Per-agent enablement** (optional) — if you only want this tool in certain
agents, disable it globally and turn it on per-agent:
```jsonc
"tools": { "translate-npu*": false },
"agent": {
  "translator": { "tools": { "translate-npu*": true } },
  "coder": { "tools": { "translate-npu*": true } }
}
```

## Step 5 — Add AGENTS.md (optional but recommended)

Place `AGENTS.md` at either:
- `.opencode/AGENTS.md` (project-local; applies only when opencode runs in this folder)
- `~/.config/opencode/AGENTS.md` (global; applies to all opencode sessions)

opencode loads this file automatically as standing instructions for your
agents. It tells the agent *when* and *how* to use the translation tool,
including chunking strategies for large texts and error handling. No
additional config change is needed — just having the file in the right place
is enough.

If you don't add AGENTS.md, the tools will still be available, but the agent
may not use them as consistently (you'd rely on prompting the agent directly
in each session).

## Step 6 — Restart opencode and verify

Restart opencode (or start it if it's not running). On startup, it should
log that the `translate-npu` MCP server connected successfully.

**Verify the tools are visible:**
In a chat session, ask the agent something like:
> "What tools do you have for translation?"

You should see `translate-npu_translate_text`, `translate-npu_translate_image`,
and `translate-npu_status` listed (note the underscore prefix — that's how
opencode namespaces MCP tools).

**Test end-to-end:**

Try a real translation request:
> "Use the translate-npu tool to translate 'Where is the nearest coffee shop?'
> into Mandarin Chinese."

The agent should:
1. Recognize it has a translation tool available.
2. Call `translate_text(text="Where is the nearest coffee shop?", source_lang="en", target_lang="zh")`.
3. Return you the Mandarin result.

If the agent doesn't automatically reach for the tool, you can also nudge it:
> "I need to translate something — use translate-npu_translate_text to
> translate 'hello world' from English to Mandarin."

## Troubleshooting

| Symptom | Cause / Fix |
|---|---|
| opencode doesn't list the `translate-npu` tools at all | ① Wrong path to `mcp_translate_server.py` in opencode.json, or ② Python at that path is missing the `mcp` or `requests` package. Debug: run `python mcp_translate_server.py` directly with the exact interpreter path from your config to see if it boots. |
| MCP server starts but crashes immediately | Check the error output; common issues are: ① `lemonade_translate_tool.py` not in the same directory as `mcp_translate_server.py`, ② Python version too old (need 3.10+), ③ Lemonade not running at the `LEMONADE_BASE_URL` address. |
| `serve-check` shows `server_reachable=False` | Lemonade Server isn't running, or the `LEMONADE_BASE_URL` is wrong. Run `lemonade-server status` to find the actual endpoint, or restart Lemonade and check the startup logs. |
| `model_registered=False` after running `setup` | The model download failed (check your internet connection and disk space), or it was registered under a different name. Re-run `python lemonade_translate_tool.py setup` with verbose error output, or check Lemonade's model list directly: `curl http://127.0.0.1:13305/v1/models \| jq '.data[].id'` to see what's actually registered. |
| `setup` fails during download | HF repo URL is invalid, or the specific file doesn't exist. Try setting `FLM_MODEL_CHECKPOINT` to include the filename, e.g. `FastFlowLM/Translategemma-4B-Instruct-NPU2:model.q4nx`, and re-run. |
| Translations are very slow (>10s each) | First inference call on the NPU has warm-up overhead. Subsequent calls should be faster. If it stays slow: ① check that the NPU is in turbo mode (`xrt-smi configure --pmode turbo` on Windows), or ② you may have dedicated GPU RAM set too high, blocking CPU access to unified RAM (AMD recommends `64/64` auto mode). |
| Agent has the tools but never uses them | ① `AGENTS.md` isn't in a path opencode reads (check `.opencode/AGENTS.md` or `~/.config/opencode/AGENTS.md`), or ② the tool is disabled for the current agent (check per-agent `"tools"` settings in Step 4), or ③ just ask the agent to use it explicitly in your next message. |
| `translate_image` returns an error | The NPU2 q4nx quantization may not include the vision tower, or FLM's OpenAI-compatible layer doesn't forward image_url parts. This is experimental; fall back to OCR + `translate_text` for now. |
