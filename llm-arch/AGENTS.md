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
  `tools/publish-hf.sh` (rebuilds, runs the tests, uploads `index.html`, the bundle, `LICENSE` and
  `tools/hf-space/README.md` as the Space card, and removes anything else). Work happens on a branch;
  publish only when the user asks. Licence: Apache 2.0 (`LICENSE`), for the `llm-arch/` folder only;
  the Space card declares `license: apache-2.0`. Pages also serves the source files (tests, tools,
  this spec), which is fine: the repository is public anyway and the page loads only `index.html` and
  the bundle.
- R3. The URL carries only the interface language (`?lang=en` / `?lang=pl`); there is no shareable model
  state, and a reload starts from the default models and the default diagram view. Models move between cards, sessions and people as
  specs (R22). The only stored state is the interface language (`localStorage` key `llm-arch:lang`).
  Language order at start: `?lang=` in the link, then the stored choice, then English. Switching sets
  `?lang=` with `history.replaceState` (no reload, no extra history entry), so a saved link keeps it;
  an unknown value is ignored.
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
  tied embedding, sliding-window layers, norms before or (OLMo 2/3, EXAONE 4) after each sublayer. Family details handled: OPT (learned positions with P + 2
  rows, biases), GPT-BigCode (multi-query), Qwen2 window (`max_window_layers`), Gemma 2/3 (4 norms,
  QK-norm, window pattern), Granite 4.0 pure-attention (dense MLP in `shared_intermediate_size`),
  multimodal configs (text model only, top-level `tie_word_embeddings`, the Hub gap explained as the
  vision part). Also supported: MLA with MTP (R29) and short-conv hybrids (R30). Rejected with a
  reason, by one deny-list (`UNSUPPORTED_TYPES` / `unsupportedListing` in `model.js`, used by the
  loader and the model list): MLA variants with extra modules or linear attention (DeepSeek-V3.2 and
  later, Kimi Linear, LongCat), linear-attention or hybrid layers (Qwen3-Next, Qwen3.5, Granite 4.0 -h-,
  Nemotron-H), state-space models (Mamba), Liquid families other than `lfm2` / `lfm2_moe`, per-layer
  embeddings (Gemma 3n), Gemma 4. GGUF files go through the same check with llama.cpp's family names
  (`UNSUPPORTED_GGUF`). OLMo 3 and EXAONE 4 also have QK-norm (full / per head): their counts
  match the Hub exactly. Attention and MLP in
  parallel (field `parallel`): GPT-NeoX (unless `use_parallel_residual` is false) and Falcon's second design
  with a norm for each, GPT-J, CodeGen, Phi, Cohere 1 and 2, Falcon 7B / 11B and StableLM 2 12B with one
  norm for both. Their details: LM head bias (`head_bias`: GPT-J, CodeGen, Phi), LayerNorm without bias
  (Cohere), RoPE on part of each head (`rope_dim`), logits × constant (Cohere), no RoPE in the full-attention
  layers of Cohere 2. ALiBi is not supported (warning). Falcon's older names `RefinedWebModel` (7B) and
  `RefinedWeb` (40B) load as `falcon`.
  A GGUF header does not say whether a block is parallel or which constants apply, so families whose order
  of operations was checked are listed (`CHECKED` in `gguf.js`). Any other loads with a warning, also when
  the parameter count is exact (Cohere 2 MoE, PLaMo); with one norm per layer it points to the field
  `parallel`. Notes on what the diagrams simplify are shared by both imports (`NOTES` in `model.js`).
  EXAONE 4 models with a window (32B) have no RoPE in their full-attention layers, 16 of 64; the 1.2B has it
  everywhere. Phi-3 and Phi-4 GGUF files keep gate and up in one tensor of 2 · ff. The first OLMo has norms
  without weights, which cannot be expressed: a note says so.
- R8. Parameter counts of all presets equal the Hub safetensors count exactly, or differ only by a
  documented storage artefact (tied LM head stored twice; GPT-2 causal-mask buffers; MLA RoPE
  `inv_freq` buffers of d_rope values per layer, as in Moonlight; both kinds of buffers in GPT-NeoX). Tested. Presets: GPT-2, Llama 3.2 1B,
  Llama 3.1 8B, Mistral 7B, Mixtral 8x7B, Qwen2.5 7B, Qwen3 0.6B / 8B / 30B-A3B, Gemma 2 9B, Gemma 3 1B,
  Phi-2, Phi-4, Pythia 6.9B, Command R 35B, OLMo 2 7B, SmolLM3 3B, LFM2 1.2B, LFM2 8B-A1B, DeepSeek-V2-Lite, DeepSeek-V3 (all exact).
- R9. Reference numbers that must not change: Qwen3 8B KV cache 147 456 B/token (BF16), 4.5 GiB at
  32K tokens; Llama 3.1 8B LoRA r=16 on all linear layers 41 943 040 trainable params; Qwen3 30B-A3B
  ≈3.3B active; full training with AdamW and BF16 autocast = 16 B/param of state; Gemma 3 1B has
  22 of 26 layers with a 512-token window; `gangel/Slayer1B-1.10-Instruct-30.11-GGUF` counts
  1 073 912 832 vs 1 073 912 851 in the GGUF, the gap being 19 `attn_value_residual` scalars;
  LFM2-1.2B 1 170 340 608 (config.json and GGUF); LFM2-8B-A1B 8 339 929 856 from config.json and
  8 339 930 560 from the GGUF (which stores the expert bias, 22 × 32); DeepSeek-V2-Lite 15 706 484 224;
  DeepSeek-V3 684 489 845 504 with its MTP module, 671 026 419 200 without (= the GGUF); MLA KV cache
  576 values per token per layer for DeepSeek (kv_lora 512 + d_rope 64).
- R27. Overview schematic (`archDiagram` in `viz.js`): a short-conv box ("Short conv (k = 3), in 10 of 16 layers") above the attention box,
  joined by "or", when L_conv > 0; MLA drawn as d → q_lora → heads and d → kv_lora → heads with its cache
  width; a dashed MTP box after the logits when n_mtp > 0; the MLP box named after the activation
  (SwiGLU, GeGLU). E > 0 with L_moe = 0 is drawn as a dense MLP; norm boxes follow `normSlots` (N_norm: 1 pre-attention,
  2 + pre-MLP, 3 + post-attention, 4 + post-MLP; `norm_pos = post` with N_norm = 2 puts both after);
  a tied LM head takes the embedding colour. Substituted values keep one decimal above 10 000 and
  print exponents explicitly (× 10^) from 1e21.
- R32. Operation graph (`opGraph` in `opgraph.js`), the second view of the Architecture section: a switch
  "Overview / Operations" starts on the R27 schematic. One forward pass, top to bottom, in true order:
  token ids, embedding, the residual stream as a thick line on the left, each sublayer leaving it and
  added back at +, final norm, LM head, softmax. It covers every supported variant (R7, R29, R30), norms
  where `normSlots` puts them, and layer kinds that alternate (conv / attention, dense / MoE) in their own
  frames with their share of the layers.
  - A parallel block: the input of the MLP branches off before attention (after the norm, when both share
    one) and runs down a rail at the right, labelled "same input"; each output has its own + on the stream.
    The overview says "in parallel, on the same input" between the two boxes. Layers of alternating kinds
    cannot be parallel: a note says so and the block is drawn in sequence.
  - Steps without weights that change the result are drawn too, from three fields without effect on any
    count: `scaling` (Gemma: embedding × √d; Gemma 2 also soft caps, 50 on attention scores and 30 on
    logits; Cohere: logits × logit_scale), `q_scale` (scores divided by √q_scale instead of √d_h: Gemma 2 27B 144, Gemma 3 27B 168) and
    `L_norope` (SmolLM3: 9 of 36 layers skip RoPE). The router bias is drawn at top-k, after the sigmoid,
    because it only affects the choice. Not drawn, with a warning: the YaRN score constant (DeepSeek) and the
    Granite multipliers.
  - Every wire is labelled with its tensor shape (s = tokens, batch left out), every matrix with input ×
    output; matrix glyph sides follow the two sizes on a log scale. Labels show symbols by default, a switch
    shows numbers; hover always gives both, the multiplication and the parameter count.
  - Color means learned weights, in the colours of the parameter bars (QK-norm and MLA norms belong to
    attention, the router to MoE, a tied head to the embedding). Steps without weights are neutral:
    white, or dark for non-linear ones (softmax, activation). Memory kept between tokens is a cylinder in its
    colour from the inference bar: the KV cache sits after RoPE, on the K and V wires (MLA: on the latent
    and the RoPE key), and its hover quotes `kv_tok`.
  - Repeated groups are dashed bubbles with a count. Groups (attention core, short conv, dense MLP next to
    MoE, experts, MTP) start closed, open on click, Enter or Space, for both models at once; "Open all" and
    "Close all". Focus stays on the button after a redraw.
  - Tests check that every step of R33 is drawn exactly once, with groups open or closed, and never above
    the steps it reads. They also read the wires back from the SVG, with groups open and closed, and
    compare what each box is connected to with the data, so a wire from the wrong place fails. Symbols and
    lane names are compared with a list written by hand. No label may overlap another, sit on a wire or leave the graph (checked in Chrome).
- R33. The forward pass is data (`forwardPass` in `steps.js`), and the operation graph only places it. Each
  step has an operation, the steps it reads, an output shape and its parameters. A block is a list of stages
  (token mixing, then the MLP); a stage holds one or more kinds of layer with their share of the L layers.
  Positions in the drawing stay manual: an automatic layout would be harder to read. Tests check, for every
  preset and a set of odd variants: shapes fit from step to step (`OPS` has one rule per kind of
  connection), slices add up to their source, no step is left unread, parameters add up to the engine's rows
  and to P_total, the KV cache and conv state match, and the order of operations equals a reference written
  by hand from the HF modeling code, as does what every step reads, for one model of each structure.
- R29. Multi-head latent attention (`deepseek_v2`, `deepseek_v3`, `kimi_k2`; GGUF `deepseek2`). Fields:
  attention type (standard / MLA), q_lora (0 = none), kv_lora, d_nope, d_rope, d_v. Q goes d → n_q ·
  (d_nope + d_rope), or through a q_lora bottleneck with its norm; KV goes d → kv_lora + d_rope (with a
  kv_lora norm) → n_q · (d_nope + d_v); output n_q · d_v → d. KV cache counts the latent form, kv_lora +
  d_rope values per token per attention layer, noting that HF Transformers 4 keeps full K and V.
  MoE layers: the first `first_k_dense_replace` are dense, then every `moe_layer_freq`-th; shared experts
  `n_shared_experts` × `moe_intermediate_size`; `topk_method = noaux_tc` adds a stored router bias (E per
  MoE layer). MTP (`num_nextn_predict_layers`): each module is one block, a 2d → d projection, three
  norms and its own embedding and LM head copies; counted in P_total, not in P_active, inference weights
  or training memory (HF Transformers does not load them for fine-tuning). GGUF has no MTP; newer conversions split kv_b into k_b / v_b and name head sizes `*_mla`.
- R30. Short convolutions (`lfm2`, `lfm2_moe`, GGUF `lfm2` / `lfm2moe`): L_conv of the L layers mix
  tokens with a gated depthwise convolution instead of attention, P_conv = 4 · d · d + d · k_conv per
  layer. Layer types from `layer_types` or `full_attn_idxs`; the MLP width from `block_ff_dim` (2/3,
  multiplier, rounded up to `block_multiple_of`); `num_dense_layers` dense MLP layers first. KV cache
  only on L − L_conv attention layers; the conv state, L_conv · d · k_conv values per sequence, does not
  grow with T. LoRA on conv adds r · 6d per layer (in_proj and out_proj); QLoRA quantizes them. The
  LFM2 expert bias is a buffer (not in safetensors), but GGUF stores it as `exp_probs_b`.
- R10. Memory model: inference = weights + KV cache (sliding-window aware), no activations. Training on
  one GPU, no sharding: 4 precision modes, 5 optimizers, full / LoRA (FP32 adapters, BF16 base) /
  QLoRA (NF4 + 0.127 or 0.5 bit constants), activations after Korthikanti et al. 2022 adapted to GQA,
  gated MLP and MoE, FlashAttention vs eager, gradient checkpointing, standard vs fused cross-entropy,
  overhead in percent.

## Adding an architecture

Start from the modeling code (HF Transformers `modeling_*.py`, or the authors' code), not from a blog post or
a diagram. Skip the steps the new family does not need.

1. Compare its forward pass with `forwardPass` in `js/steps.js`, line by line: projections, norms, position
   encoding, cache, constant multipliers, caps, router, residual adds. Constants without parameters are the
   easiest to miss, because no count reveals them.
2. Fields: add what is missing to `FIELDS` and the defaults in `js/model.js`, so that older specs still load.
   An optional field must leave existing models unchanged by default.
3. Import: map `config.json` in `fromHFConfig` and the header in `js/gguf.js`. llama.cpp names families
   differently. What cannot be expressed goes on both deny-lists (`UNSUPPORTED_TYPES`, `UNSUPPORTED_GGUF`);
   what is expressed only roughly gets a warning in the card.
4. Formulas: parameters, KV cache and training memory in `js/engine.js`. The count must match the Hub exactly
   for at least one real model of the family (R8).
5. Steps: in `js/steps.js`, a step without weights is one `b.add(...)`; a new kind of attention or MLP is a new
   part, a function that lists its steps and is named in `stages`. A new kind of connection needs a rule in `OPS`.
6. Drawing: one `pill`, `matrix` or `circle` with the step's id in `js/opgraph.js`; a new part needs a drawing
   function and an entry in `PARTS`. An undrawn step fails the tests. The overview (`js/viz.js`) does not
   read the steps yet: update it by hand.
7. Reference: write the expected order of operations in the test "the order of operations of every preset",
   from the modeling code and never by copying the output of `forwardPass`.
8. Polish texts, `node tools/build.mjs`, the tests, then both views in Chrome with groups open and closed.

To check a count without downloading weights, build the model from its config on PyTorch's meta device and
count its parameters; the Hub count may include buffers or a tied head stored twice.

Not possible without changing the structure: parallel blocks whose layers alternate in kind, more than one
residual stream, layers with a different number of stages.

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
  GPTQ, AWQ, MLX, bnb, FP8 and similar copies, no adapters or tokenizers) and text LLMs only, always,
  with no switch (the calculator models nothing else): no speech, embedding, vision-language or omni
  models, no speculative-decoding drafters (DFlash, draft, EAGLE); top 10 / 30 / 100 / all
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

- R15. Two cards (A blue, B orange) share one scenario. Field groups follow the schematic: "Embedding
  and LM head" (V, P, positions, tie, MTP), "Block × L" (d, L, norm type, N_norm, norm position), "Attention" (type,
  heads, MLA fields, biases, QK-norm, window, short-conv layers), "MLP / MoE" (type, activation, sizes,
  experts, router bias). They start at the same height in both cards (CSS subgrid), whatever the loader
  panel height. Below 900 px the field grids tighten and the scenario stacks; A and B stay side by side
  down to 760 px, then stack, with no horizontal scrolling. Fields that do not apply are hidden, values
  kept (`show` in FIELDS): expert fields when E = 0 (behind a one-line hint), MLA fields for standard
  attention and n_kv, d_h, Q/K/V bias, QK-norm for MLA, k_conv without short-conv layers, norm position
  unless N_norm = 2. A field hidden
  on either side is not compared (R16).
- R31. Architecture labels in standard abbreviations, computed live from the effective architecture
  (`archTags` in `engine.js`): in each group legend and, joined, as a line under the model name. E.g.
  `RoPE`, `tied embeddings` / `untied embeddings`, `MTP ×1`; `RMSNorm`, `sandwich norm`, `post-norm`; `MHA` / `MQA` /
  `GQA 4:1` / `MLA`, `QK-norm`, `QKV bias`, `SWA 512 ×22`, `conv 10/16`; `SwiGLU` / `GeGLU` / `GELU`,
  `MoE 128 top-8`, `+1 shared`, `MoE 58/61`. Labels are technical terms and stay English in Polish; each
  explains itself on hover (translated). A label the other model lacks in the same group gets the R16
  glow, and its hover adds what the other model has there ("B has here: MLA").
  Activation (`hidden_act`) only names the MLP; it changes no count.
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
  Diagrams sit in the same two columns as the cards and are not cramped vertically; two operation graphs
  stack below 1200 px, where their labels would get too small. Below 560 px a graph keeps its 500 px width
  and scrolls inside its own frame; the page itself never scrolls sideways.
- R19. Base font 15px (larger was rejected). Number inputs are right-aligned and narrower than their
  grid cell (about 9rem), which keeps its width for the long labels. Field-group colors match component
  colors in schematics and bars (the MLP / MoE group takes c4, the dense MLP colour; experts are c5); the
  categorical palette is validated for light and dark (dataviz validator). Bar segments are focusable and
  show the same tooltip on keyboard focus as on hover.
- R20. Footer, small and muted: Grzegorz Anioł, appga.pl, huggingface.co/gangel, consonata.com, ffleet.app,
  grzegorz-aniol.github.io/llm-arch (this page, also useful on the Hugging Face Space).
- R21. Language switch EN | PL in the header; English is the default; the choice survives a reload and
  goes into the link as `?lang=` (R3).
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
