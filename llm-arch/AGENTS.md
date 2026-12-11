# llm-arch: spec and requirements

> **Maintenance rule.** This file is the current specification of the app, not a changelog. Keep it
> true to the code in the same change that alters behaviour: add a requirement for a new feature,
> rewrite the existing one when a requirement changes, delete it when the feature is removed.
> Never append history, dates or "was / now" notes. Keep each requirement short, testable and in its section;
> keep numbers stable (do not renumber; retired numbers stay unused).

Static calculator for decoder-only Transformer LLMs: parameter count, inference memory,
training and fine-tuning memory, two models side by side. Code layout and dev commands: `README.md`.
This file is the contract: a change that breaks a requirement below is a regression.

## Platform

- R1. No server and no runtime dependencies. `index.html` opened from disk (`file://`) must work,
  including Hugging Face fetches. Hence the page loads one classic script, `llm-arch.bundle.js`,
  built by `tools/build.mjs` from `js/*.js` + `data/presets.json`. Rebuild after every change to `js/` or
  `data/`; a test fails when the bundle is stale or does not compile. `tools/serve.py` (no-cache) is optional.
- R2. Hosting target: GitHub Pages folder of `grzegorz-aniol.github.io` (`/llm-arch/`). A Hugging Face
  static Space may mirror it later. Local draft only until the user asks to commit or publish.
- R3. Nothing is kept in the URL and there is no shareable link; a reload starts from the default models.
  Models move between cards, sessions and people as specs (R22).
- R24. Untrusted input: pasted specs and configs, Hub listings and GGUF headers. Every architecture goes
  through `normalizeArch` (each field coerced to its type and range, select values whitelisted, names
  bounded plain text); a pasted spec is validated strictly by `importSpec` (bad value = rejected with the
  field named, unknown keys dropped, repo must match `org/name`, reference count must be an integer);
  every value inserted into HTML, attributes included, is escaped. Tests feed hostile payloads.

## Transparency

- R4. Every numeric value shows its formula in symbols, then with numbers filled in, then the result.
  The value is computed by evaluating that same formula string (`js/expr.js`), never separately.
  Text rows (e.g. attention type) show their rule.
- R5. Every fact a diagram shows (query heads per KV head, active experts, tied embedding, sliding
  window, norms, biases) also appears as a number or text row in the results table.
- R6. Approximate estimates (activations, logits, overhead) carry `≈` and name their source/assumption.

## Model scope and correctness

- R7. Supported: MHA/GQA/MQA, explicit head dim, Q/K/V and output biases, QK-norm (per head or full),
  gated (3 matrices) or standard (2) MLP, MoE (routed experts, top-k, shared experts, router, mixed
  dense/MoE layers), RMSNorm or LayerNorm, 2 or 4 norms per layer, RoPE or learned positions,
  tied embedding, sliding-window layers. Rejected with a reason: MLA (DeepSeek), linear-attention
  or hybrid layers, state-space and convolution models (e.g. Liquid LFM).
- R8. Parameter counts of all presets equal the Hub safetensors count exactly, or differ only by a
  documented storage artefact (tied LM head stored twice; GPT-2 causal-mask buffers). Tested.
- R9. Reference numbers that must not change: Qwen3 8B KV cache 147 456 B/token (BF16), 4.5 GiB at
  32K tokens; Llama 3.1 8B LoRA r=16 on all linear layers 41 943 040 trainable params; Qwen3 30B-A3B
  ≈3.3B active; full training with AdamW and BF16 autocast = 16 B/param of state; Gemma 3 1B has
  22 of 26 layers with a 512-token window; `gangel/Slayer1B-1.10-Instruct-30.11-GGUF` counts
  1 073 912 832 vs 1 073 912 851 in the GGUF, the gap being 19 `attn_value_residual` scalars.
- R10. Memory model: inference = weights + KV cache (sliding-window aware), no activations. Training on
  one GPU, no sharding: 4 precision modes, 5 optimizers, full / LoRA (FP32 adapters, BF16 base) /
  QLoRA (NF4 + 0.127 or 0.5 bit constants), activations after Korthikanti et al. 2022 adapted to GQA,
  gated MLP and MoE, FlashAttention vs eager, gradient checkpointing, standard vs fused cross-entropy,
  overhead in percent.

## Loading models

- R11. Sources: presets; Hugging Face owner + model lists; any `org/model` or URL; a pasted spec or `config.json`;
  for repos without `config.json`, the GGUF header via HTTP range requests (2 MiB doubling to 64 MiB,
  never the weights), with the tensor-list sum as the reference count and unmodelled tensors named.
- R12. Owner list: LiquidAI, Qwen, SlayerLab, speakleash, unsloth, plus "other owner…" with a text field.
  Real `<select>` dropdowns, not datalists. Model list shows full-precision models only (no GGUF,
  GPTQ, AWQ, MLX, bnb, FP8 and similar copies, no adapters or tokenizers); "Text LLMs only" on by
  default; top 10 / 30 / 100 / all by 30-day downloads, default 30. Option text is `name size`,
  plus `· gated` / `· not supported`; no download counts; unsupported models are disabled.
- R13. Preset, owner and model lists are in natural alphanumeric order (Qwen3-4B before Qwen3-14B,
  case ignored); the model list picks the top N by downloads, then sorts by name.
- R14. A failed load empties the card: "No model loaded", fields blank and disabled, no model selected,
  results "—", nothing compared. Never keep the previous model's values. A Hub 401 means
  "not found, private, or gated", never just "gated". Loads never race: the user's latest action on a
  card (preset, load, pick, paste) wins over a slower earlier request, which is dropped; Load shows a
  spinner and is disabled while busy.

- R22. Model spec exchange, per card. "Copy spec" in the card header puts one model's JSON on the clipboard
  (`"format": "llm-arch-model"`, `version` 1, `name`, `source` {kind, repo}, full `loaded` architecture,
  `edited` with the changed fields only, `reference` {params, source, note}; no scenario). A one-line
  "Paste" field per card loads on Ctrl+V at once (the text never fills the field) and detects an llm-arch
  spec or a Hugging Face `config.json`; anything else empties the card with the reason (R14). No textarea,
  no clipboard-read permission. "Clear" in the header empties the card. The preset list opens on a
  non-selectable "choose a preset…" placeholder, plus "Custom (default values)".

## Comparison and UI

- R15. Two cards (A blue, B orange) share one scenario. Field groups (Dimensions, Attention, MLP / MoE,
  Other) start at the same height in both cards (CSS subgrid), whatever the loader panel height.
- R16. Differing fields are highlighted on both sides: ▲ / ▼ with the percentage relative to the other
  side for numbers, on a light green (higher) or light red (lower) field; ≠ on yellow otherwise. No percentage against zero (arrow only); blank fields and empty cards
  are never compared. The table has a "B vs A" column and an "only differing rows" filter; a row that is a number on one side
  and a text on the other shows "differs", never NaN.
- R17. Editing a field never re-renders the inputs (focus and typing must survive); results update while typing.
  A typed value is stored exactly as typed (only its own type and range are enforced), never changed because
  of another field. Minimums and limits between fields (k ≤ E, L_moe ≤ L, L_swa ≤ L, n_kv ≤ n_q, W = 0 ignores
  L_swa) apply only inside compute and are listed live in the card. A field left blank shows its value again on blur.
- R18. Page order: model cards, Architecture, Scenario, charts, Results, Symbols and Assumptions, footer.
  Schematics sit in the same two columns as the cards and are not cramped vertically.
- R19. Base font 15px (larger was rejected). Number inputs are right-aligned and narrower than their
  grid cell (about 9rem), which keeps its width for the long labels. Field-group colors match component colors in schematics
  and bars; the categorical palette is validated for light and dark (dataviz validator).
- R20. Footer, small and muted: Grzegorz Anioł, appga.pl, huggingface.co/gangel, consonata.com, ffleet.app.

## Pending

- R21 (not done). Language switch: English (default) and Polish. Polish translates UI text only, never
  symbols (`n_kv`, `d_h`), formal abbreviations (LoRA, QLoRA, GQA, MoE, RoPE, KV cache), paper titles,
  or established technical names (FlashAttention, AdamW, RMSNorm, safetensors).
- R23 (not done). Manual edits: a field differing from the loaded value gets a dashed outline in the card
  colour (outline, so it combines with the R16 diff fill) and a ↺ restore button by its label; Esc restores;
  typing the original value back clears the mark. Group legend and card header show the count of changed
  fields with restore-group / "Restore all"; "Clear" empties the card (R14). An edited model is labelled
  "(modified)" everywhere, and its reference-count difference shows "—" with a note. Scenario fields work
  the same against the defaults, with "Reset scenario".
- R25 (not done). Diff marking replaces the R16 green/red fills: a differing field (any type) gets one
  neutral violet glow (`box-shadow`, palette c7) on both sides, normal fill and border; the direction and
  size live in a larger, semibold pill in text ink: ▲ / ▼ with signed percent relative to the other side
  (both sides, as now), ≠ for non-numbers, arrow only against zero. No red or green.
- R26 (not done). Review fixes: one deny-list shared by the model list and the loader; split GGUF and ignored Range handled;
  OPT, gpt_bigcode, Qwen2 window, multimodal tie fixed; E>0 with L_moe=0 drawn and warned; narrow layout
  keeps A and B side by side down to ~760 px; MoE fields collapse when E=0; a loading indicator.

## Verify a change

```sh
node tools/build.mjs && node --test tests/
```

Then open `index.html` from disk in Chrome (headless is fine) and check: the page starts, fields accept
typing after clicking between them, an owner list loads and a model loads, a failed load empties the card.
Do not copy code or data from Sebastian Raschka's memory calculator (no licence); only the idea.
