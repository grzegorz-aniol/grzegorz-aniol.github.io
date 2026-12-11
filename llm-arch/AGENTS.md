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
- R2. Hosting: GitHub Pages of `grzegorz-aniol.github.io`, branch `main`, at `/llm-arch/`; a push to `main`
  publishes. Mirror: the free static Hugging Face Space `gangel/llm-arch`, updated only by
  `tools/publish-hf.sh` (rebuilds, runs the tests, uploads `index.html`, the bundle and
  `tools/hf-space/README.md` as the Space card, and removes anything else). Work happens on a branch;
  publish only when the user asks.
- R3. Nothing is kept in the URL and there is no shareable link; a reload starts from the default models.
  Models move between cards, sessions and people as specs (R22). The only stored state is the interface
  language (`localStorage` key `llm-arch:lang`).
- R24. Untrusted input: pasted specs and configs, Hub listings and GGUF headers. Every architecture goes
  through `normalizeArch` (each field coerced to its type and range, select values whitelisted, names
  bounded plain text); a pasted spec is validated strictly by `importSpec` (bad value = rejected with the
  field named, unknown keys dropped, repo must match `org/name` with each part starting with a letter or
  digit, reference count must be an integer);
  every value inserted into HTML, attributes included, is escaped. No work grows with an input value before
  it is bounded (e.g. MoE layers are counted with arithmetic, not a loop over `num_hidden_layers`), so a
  huge number cannot freeze the tab. Tests feed hostile payloads.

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
  tied embedding, sliding-window layers. Family details handled: OPT (learned positions with P + 2
  rows, biases), GPT-BigCode (multi-query), Qwen2 window (`max_window_layers`), Gemma 2/3 (4 norms,
  QK-norm, window pattern), Granite 4.0 pure-attention (dense MLP in `shared_intermediate_size`),
  multimodal configs (text model only, top-level `tie_word_embeddings`, the Hub gap explained as the
  vision part). Rejected with a reason, by one deny-list (`UNSUPPORTED_TYPES` / `unsupportedListing` in
  `model.js`, used by the loader and the model list): MLA (DeepSeek V2+, Kimi), linear-attention or
  hybrid layers (Qwen3-Next, Qwen3.5, Granite 4.0 -h-, Nemotron-H), state-space and convolution models
  (Mamba, Liquid LFM), per-layer embeddings (Gemma 3n).
- R8. Parameter counts of all presets equal the Hub safetensors count exactly, or differ only by a
  documented storage artefact (tied LM head stored twice; GPT-2 causal-mask buffers). Tested.
- R9. Reference numbers that must not change: Qwen3 8B KV cache 147 456 B/token (BF16), 4.5 GiB at
  32K tokens; Llama 3.1 8B LoRA r=16 on all linear layers 41 943 040 trainable params; Qwen3 30B-A3B
  ≈3.3B active; full training with AdamW and BF16 autocast = 16 B/param of state; Gemma 3 1B has
  22 of 26 layers with a 512-token window; `gangel/Slayer1B-1.10-Instruct-30.11-GGUF` counts
  1 073 912 832 vs 1 073 912 851 in the GGUF, the gap being 19 `attn_value_residual` scalars.
- R27. Schematic: E > 0 with L_moe = 0 is drawn as a dense MLP; norm boxes follow N_norm (1 pre-attention,
  2 + pre-MLP, 3 + post-attention, 4 + post-MLP). Substituted values keep one decimal above 10 000 and
  print exponents explicitly (× 10^) from 1e21.
- R10. Memory model: inference = weights + KV cache (sliding-window aware), no activations. Training on
  one GPU, no sharding: 4 precision modes, 5 optimizers, full / LoRA (FP32 adapters, BF16 base) /
  QLoRA (NF4 + 0.127 or 0.5 bit constants), activations after Korthikanti et al. 2022 adapted to GQA,
  gated MLP and MoE, FlashAttention vs eager, gradient checkpointing, standard vs fused cross-entropy,
  overhead in percent.

## Loading models

- R11. Sources: presets; Hugging Face owner + model lists; any `org/model` or URL; a pasted spec or `config.json`;
  for repos without `config.json`, the GGUF header via HTTP range requests (2 MiB, doubling to 64 MiB,
  each request fetching only the missing bytes; any answer but 206 is cancelled, so weights are never
  downloaded), with the tensor-list sum as the reference count and unmodelled tensors named. A split
  GGUF (`-00001-of-0000N`) reads every shard's header and counts all tensors.
- R12. Owner list: LiquidAI, Qwen, SlayerLab, speakleash, unsloth, plus every other owner in use this page
  view (typed, or from a preset, repo or spec), shown by name in both cards, never as "other owner…".
  "other owner…" turns the field in place into a text input with "List models"; Enter lists, Esc or
  leaving it empty returns to the list.
  Real `<select>` dropdowns, not datalists. Model list shows full-precision models only (no GGUF,
  GPTQ, AWQ, MLX, bnb, FP8 and similar copies, no adapters or tokenizers); "Text LLMs only" on by
  default and also hides speculative-decoding drafters (DFlash, draft, EAGLE); top 10 / 30 / 100 / all
  by 30-day downloads, default 30. Option text is `name size`, plus `· gated` / `· not supported`; no
  download counts; models the loader would reject (R7) are disabled. The Hub listing stops at 1000
  repos, shown as "1000+".
- R28. The owner and model lists show where the card's model comes from. After a preset, a load from a repo
  (model list, `org/model` or URL, GGUF included) or a pasted spec with a repo, the owner field holds the
  repo's owner (a listed owner matched case-insensitively, any other added by name, R12) and the model
  list selects the repo, adding it when it is outside the top N or the filter. "Custom", a pasted config
  and a spec without a repo keep the owner list as it was. The default cards fill their lists on page
  start; a list that fails then says so in the list only. Preset options read "owner / name size"
  (e.g. "unsloth / Llama 3.1 8B"), sorted by that text; the model name elsewhere stays "name size".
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
  Below 900 px the field grids tighten and the scenario stacks; A and B stay side by side down to
  760 px, then stack, with no horizontal scrolling. A dense model (E = 0) hides its expert fields
  (k, ff_e, S, ff_s, L_moe) behind a one-line hint; typing E > 0 shows them.
- R16. Fields where A and B differ get one neutral violet glow (`box-shadow`, palette c7) on both sides,
  whatever the type or direction; fill and border stay normal. The direction and size sit in a semibold
  pill next to the label, in text ink: ▲ / ▼ with the signed percentage relative to the other side (both
  sides, so P can read −69 % in A and +220 % in B), ≠ for non-numbers, the arrow alone against zero. No red
  or green anywhere. Blank fields and empty cards are never compared. The table has a "B vs A" column and an
  "only differing rows" filter; a row that is a number on one side and a text on the other shows
  "differs", never NaN.
- R17. Editing a field never re-renders the inputs (focus and typing must survive); results update while typing.
  A typed value is stored exactly as typed (only its own type and range are enforced), never changed because
  of another field. Minimums and limits between fields (k ≤ E, L_moe ≤ L, L_swa ≤ L, n_kv ≤ n_q, W = 0 ignores
  L_swa) apply only inside compute and are listed live in the card; each note quotes the typed values
  (k = 200 is more than E = 128), never the clamped ones. A field left blank shows its value again on blur.
- R23. Manual edits. Every model keeps its values as loaded (`orig`). A field that differs from it gets a
  dashed outline in the card colour (`outline`, so it combines with the R16 glow) and a ↺ button after its
  label, whose tooltip names the loaded value; ↺ or Esc in the field restores it in place (focus stays);
  typing the loaded value back clears the mark. Each group legend shows "n changed ↺"; the card header
  shows "modified (n)" and "Restore all". An edited model is "Name (modified)" in diagrams, bars and table
  headers, and its "Difference vs reference" row shows "—" (the reference counts the model as loaded).
  Scenario fields work the same against the defaults, with "Reset scenario (n)" next to the heading.
- R18. Page order: model cards, Architecture, Scenario, charts, Results, Symbols and Assumptions, footer.
  Schematics sit in the same two columns as the cards and are not cramped vertically.
- R19. Base font 15px (larger was rejected). Number inputs are right-aligned and narrower than their
  grid cell (about 9rem), which keeps its width for the long labels. Field-group colors match component
  colors in schematics and bars (the MLP / MoE group takes c4, the dense MLP colour; experts are c5); the
  categorical palette is validated for light and dark (dataviz validator). Bar segments are focusable and
  show the same tooltip on keyboard focus as on hover.
- R20. Footer, small and muted: Grzegorz Anioł, appga.pl, huggingface.co/gangel, consonata.com, ffleet.app.
- R21. Language switch EN | PL in the header; English is the default and the choice survives a reload (R3).
  Polish translates UI text only, never symbols (`n_kv`, `d_h`), formulas, numbers or their format, model
  names, formal abbreviations (LoRA, QLoRA, GQA, MoE, RoPE, KV cache), paper titles, or established
  technical names (FlashAttention, AdamW, RMSNorm, safetensors); its grammar, spelling and diacritics are
  correct, and counts avoid number-dependent plural forms. One dictionary, `js/i18n_pl.js`, keyed by the
  English text with `{name}` placeholders; code calls `t()`. Messages kept in state (warnings, errors,
  limit notes) are `msg()` objects, so switching also translates them, and they serialize in English
  (specs stay English). Static page text carries `data-i18n`. A test runs every preset, method, precision
  and optimizer in Polish and fails on any missing key or a placeholder or protected term lost in a translation.

## Verify a change

```sh
node tools/build.mjs && node --test tests/
```

Then open `index.html` from disk in Chrome (headless is fine) and check: the page starts, fields accept
typing after clicking between them, an owner list loads and a model loads, a failed load empties the card.
Do not copy code or data from Sebastian Raschka's memory calculator (no licence); only the idea.
