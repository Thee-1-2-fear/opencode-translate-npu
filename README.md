# translate-npu — Local Mandarin Translation MCP Tool

Runs `FastFlowLM/Translategemma-4B-Instruct-NPU2` on the AMD Ryzen AI XDNA2
NPU via Lemonade Server, and exposes it to opencode as an MCP tool so the
coding agent can translate requests/responses through it.

## Files

| File | Purpose |
|---|---|
| `lemonade_translate_tool.py` | Talks to Lemonade's REST API: registers/loads the model, sends translation requests. Also usable standalone or from a raw agent loop. |
| `mcp_translate_server.py` | Wraps the above as an MCP stdio server (`translate_text`, `translate_image`, `status`). This is what opencode connects to. |
| `AGENTS.md` | Instructions telling the opencode agent when/how to call the tool, including 16k-context chunking rules. |

## Prerequisites

- Lemonade Server installed and running, with the FastFlowLM/NPU backend
  installed (you've already done this as part of your Ollama/Lemonade/FLM
  setup).
- Confirm the server's actual address — this guide assumes
  `http://127.0.0.1:13305/v1`, matching your existing `opencode.json`
  `lemonade` provider entry. If yours differs, adjust the env var in Step 1.
- Python 3.10+
- opencode installed and already working with at least one model.

## Step 1 — Install dependencies

```bash
pip install requests mcp
```

Set these if your setup differs from the defaults baked into
`lemonade_translate_tool.py`:

```bash
export LEMONADE_BASE_URL="http://127.0.0.1:13305/v1"      # your Lemonade endpoint
export LEMONADE_TRANSLATE_MODEL="user.TranslateGemma-4B-NPU"  # name to register the model under
export FLM_MODEL_CHECKPOINT="FastFlowLM/Translategemma-4B-Instruct-NPU2"
```

On Windows (PowerShell), use `$env:LEMONADE_BASE_URL = "..."` instead.

> `user.TranslateGemma-4B-NPU` is a fresh name — it will **not** collide with
> the existing `translategemma-4B` GGUF model already in your `opencode.json`,
> which is a different (non-NPU) build.

## Step 2 — Register and load the model in Lemonade

Do this once (idempotent — safe to re-run):

```bash
python lemonade_translate_tool.py setup
```

This calls Lemonade's `/pull` endpoint with `recipe: "flm"` to register and
download the checkpoint, then `/load` to push it onto the NPU. First run will
take a while (model download). If it can't resolve the bare HF repo to a
single file, set `FLM_MODEL_CHECKPOINT` to include the file, e.g.
`FastFlowLM/Translategemma-4B-Instruct-NPU2:model.q4nx`, and re-run.

Verify:

```bash
python lemonade_translate_tool.py serve-check
```

Expected output:

```
base_url        : http://127.0.0.1:13305/v1
server healthy  : True
model registered: True
```

Then do a real translation as a sanity check:

```bash
python lemonade_translate_tool.py translate "Good morning" en zh
```

## Step 3 — Verify the MCP server runs standalone

```bash
python mcp_translate_server.py
```

It should hang waiting for stdio input with no errors printed — that's
correct, it's waiting for an MCP client. Ctrl+C to exit.

Optional: check it with the official MCP inspector before trusting opencode
to talk to it:

```bash
npx -y @modelcontextprotocol/inspector python mcp_translate_server.py
```

Confirm the inspector lists three tools (`translate_text`, `translate_image`,
`status`) and that calling `status` returns `server_reachable=True
model_registered=True`.

## Step 4 — Add the MCP server to opencode.json

Add an `mcp` block alongside your existing `provider` config. Use the
**absolute path** to `mcp_translate_server.py` on your machine, and whatever
Python interpreter has `requests`/`mcp` installed (a venv path if you're
using one):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "lemonade": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Lemonade (NPU or GPU)",
      "options": {
        "baseURL": "http://127.0.0.1:13305/v1"
      },
      "models": {
        "qwen3-8B-gpu": { "limit": { "context": 30000, "output": 7000 } },
        "DeepSeek-R1-gpu": { "limit": { "context": 30000, "output": 7000 } },
        "OmniCoder-9B-GGUF-Q4_K_M": { "limit": { "context": 20000, "output": 7000 } },
        "translategemma-4B": { "limit": { "context": 20000, "output": 7000 } }
      }
    }
  },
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

Notes:

- The `provider` block (your existing config) is unrelated to this MCP
  server — it's how opencode picks *which model powers a session*. The `mcp`
  block is a separate mechanism: tools the currently-active model can call.
  You don't need to touch `provider` for the MCP tool to work.
- Setting `environment` here means the MCP server doesn't depend on your
  shell's exported env vars — it'll work the same whether opencode is
  launched from a terminal or a GUI.
- If you only want this tool available to a specific agent rather than every
  session, disable it globally and re-enable per-agent:
  ```jsonc
  "tools": { "translate-npu*": false },
  "agent": { "coder": { "tools": { "translate-npu*": true } } }
  ```

## Step 5 — Add AGENTS.md

Place `AGENTS.md` at `.opencode/AGENTS.md` (project-local) or
`~/.config/opencode/AGENTS.md` (global, applies everywhere). opencode loads
this automatically as standing instructions — no config change needed beyond
having the file in one of those locations.

## Step 6 — Restart and verify

Restart opencode. On startup it should log that `translate-npu` connected.
In a session, check the tool is visible (e.g. ask "what tools do you have
available related to translation?") and confirm the names match what
AGENTS.md expects: `translate-npu_translate_text`,
`translate-npu_translate_image`, `translate-npu_status`.

Then try it end to end:

> "Use the translate-npu tool to translate 'Where is the nearest coffee
> shop?' into Mandarin."

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| opencode doesn't show `translate-npu` tools at all | Wrong path in `command`, or Python at that path is missing `mcp`/`requests`. Test Step 3 with the exact interpreter path from your config. |
| `server_reachable=False` from `status` | Lemonade isn't running, or `LEMONADE_BASE_URL` port is wrong. Re-check with `lemonade-server status` or however you're launching `lemond`. |
| `model_registered=False` after `setup` | The `pull` call failed silently or used a different name than `LEMONADE_TRANSLATE_MODEL`. Re-run `serve-check`, and check Lemonade's own model list (`curl http://127.0.0.1:13305/v1/models`) for what it actually registered. |
| Pull fails to find the checkpoint file | Add the explicit file suffix to `FLM_MODEL_CHECKPOINT`, e.g. `:model.q4nx`. |
| Translations time out | First call after `load` can be slow (NPU warm-up). If it's consistently slow, check `xrt-smi` / turbo mode is enabled on the NPU. |
| Agent isn't using the tool unprompted | AGENTS.md isn't in a path opencode reads, or the tool is disabled for the active agent (see the per-agent `tools` note in Step 4). |
