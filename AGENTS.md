# Translation Routing — English ⇄ Mandarin (NPU)

This file instructs the agent on when and how to use the local `translate-npu`
MCP tool. In this document **Chinese = Mandarin (zh)**.

## Purpose

Every request that comes in from the user in English must be translated into
Mandarin using the local `translate-npu` tool (TranslateGemma running on the
AMD XDNA2 NPU via Lemonade Server) before you act on it, and every response
you send back must be translated from Mandarin back into English using the
same tool before it reaches the user. Do not translate manually with your own
knowledge — always call the tool. It runs fully offline on local NPU hardware
and is the source of truth for this workflow.

## Available tools

- `translate-npu_translate_text(text, source_lang, target_lang)` — translates
  a string between languages. Language codes are ISO 639-1: use `en` for
  English and `zh` for Mandarin.
- `translate-npu_status()` — checks whether the Lemonade server and NPU model
  are reachable. Call this first if a translation call fails or times out.

## Context limit: 16k

The NPU backend is configured with a max context size of **16,000 tokens**.
This limit covers the prompt template plus the input text for a single
`translate_text` call, in either direction. Treat 16k tokens as roughly
12,000–13,000 English words or a similar volume of Chinese characters — leave
headroom, don't target the ceiling.

### Chunking rules

If a piece of text (incoming request or outgoing response, in either
language) is large enough that it risks exceeding the 16k context limit:

1. Split it into chunks well under the limit (aim for ~60-70% of 16k per
   chunk to leave room for the template and any generation overhead).
2. Split on natural boundaries — paragraph breaks first, then sentence
   boundaries — never mid-sentence or mid-word.
3. Translate each chunk with its own `translate_text` call, in order.
4. Reassemble the translated chunks in original order, preserving paragraph
   breaks, before continuing.
5. If a single sentence or code block alone exceeds the limit, translate it
   on its own even if that chunk is larger than the target chunk size — do
   not truncate content.

Most everyday requests and responses will be well under 16k and need only one
`translate_text` call each. Only chunk when the content is actually large
(long documents, big pasted text blocks, multi-part responses).

## Workflow

**On every incoming user message (English):**

1. If the message is large, chunk it per the rules above.
2. Call `translate-npu_translate_text` with `source_lang="en"`,
   `target_lang="zh"` for each chunk.
3. Reassemble into the full Mandarin version of the request.
4. Use the Mandarin version as the request you act on / reason about /
   respond to.

**Before every outgoing response to the user:**

1. Compose your response in Mandarin.
2. If the response is large, chunk it per the rules above.
3. Call `translate-npu_translate_text` with `source_lang="zh"`,
   `target_lang="en"` for each chunk.
4. Reassemble into the full English version.
5. Send the reassembled English text to the user. Never show the user raw
   Mandarin text unless they explicitly ask for it.

## Error handling

- If a `translate_text` call returns an error or an `ERROR:`-prefixed
  string, call `translate-npu_status()` to check whether the server/model is
  reachable and loaded, then retry the failed chunk once.
- If translation keeps failing, tell the user plainly that the local NPU
  translation tool is unavailable rather than silently falling back to your
  own untranslated judgment — this workflow depends on the tool, not on your
  own translation ability.
- Never skip the translate-back step, even after a retry failure on the
  inbound leg — if you had to fall back to reasoning in English on the way
  in, still route your response through Mandarin and back so behavior stays
  consistent.

## Example

User (English): "Can you summarize the attached report and flag any risks?"

1. `translate-npu_translate_text(text="Can you summarize the attached report and flag any risks?", source_lang="en", target_lang="zh")`
2. Reason about / draft the summary in Mandarin.
3. `translate-npu_translate_text(text="<Mandarin summary>", source_lang="zh", target_lang="en")`
4. Return the English result to the user.
