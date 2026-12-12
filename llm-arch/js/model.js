import { msg, LocError } from './i18n.js';

// Architecture description used by the calculator, and conversion from a
// Hugging Face config.json. Only decoder-only Transformers are supported.

// Form fields, in four groups that follow the schematic: embedding and LM head, the block, attention, MLP.
// `sym` is the symbol used in formulas. `show` hides a field that does not apply to this architecture
// (its value is kept). `optional` marks fields added after spec version 1 was defined: a spec without
// them gets the neutral default silently.
const MLA = (a) => a.attn === 'mla';
const STD = (a) => a.attn !== 'mla';
const MOE = (a) => a.E > 0;
export const FIELDS = [
  { key: 'V', sym: 'V', label: 'Vocabulary size', group: 'Embedding and LM head', type: 'int', min: 1 },
  { key: 'P', sym: 'P', label: 'Max context (positions)', group: 'Embedding and LM head', type: 'int', min: 1 },
  { key: 'pos', label: 'Positions', group: 'Embedding and LM head', type: 'select',
    options: [['rope', 'RoPE (no parameters)'], ['learned', 'learned (P × d)']] },
  { key: 'tie', label: 'Tied embedding / LM head', group: 'Embedding and LM head', type: 'bool' },
  { key: 'head_bias', label: 'LM head bias (V)', group: 'Embedding and LM head', type: 'bool', optional: true },
  { key: 'n_mtp', sym: 'n_mtp', label: 'MTP modules', group: 'Embedding and LM head', type: 'int', min: 0, optional: true,
    help: 'Multi-token prediction modules (DeepSeek-V3): extra blocks that predict tokens further ahead' },

  { key: 'scaling', label: 'Constant scaling', group: 'Embedding and LM head', type: 'select', optional: true,
    options: [['none', 'none'], ['emb', 'embedding × √d (Gemma)'], ['caps', 'embedding × √d and soft caps (Gemma 2)'], ['logits', 'logits × constant (Cohere)']] },

  { key: 'd', sym: 'd', label: 'Hidden size', group: 'Block × L', type: 'int', min: 1 },
  { key: 'L', sym: 'L', label: 'Layers', group: 'Block × L', type: 'int', min: 1 },
  { key: 'norm', label: 'Norm type', group: 'Block × L', type: 'select',
    options: [['rmsnorm', 'RMSNorm (weight)'], ['layernorm', 'LayerNorm (weight + bias)'], ['layernorm_w', 'LayerNorm without bias (weight)']] },
  { key: 'N_norm', sym: 'N_norm', label: 'Norms per layer', group: 'Block × L', type: 'int', min: 0 },
  { key: 'norm_pos', label: 'Norm position', group: 'Block × L', type: 'select', show: (a) => a.N_norm === 2, optional: true,
    options: [['pre', 'before attention and MLP'], ['post', 'after attention and MLP']] },

  { key: 'parallel', label: 'Attention and MLP in parallel', group: 'Block × L', type: 'bool', optional: true,
    help: 'Both read the same input, and both outputs are added to the stream (GPT-NeoX, Falcon, Phi-2, Command R)' },

  { key: 'attn', label: 'Attention type', group: 'Attention', type: 'select', optional: true,
    options: [['std', 'MHA / GQA / MQA'], ['mla', 'MLA (multi-head latent)']] },
  { key: 'n_q', sym: 'n_q', label: 'Query heads', group: 'Attention', type: 'int', min: 1 },
  { key: 'n_kv', sym: 'n_kv', label: 'KV heads', group: 'Attention', type: 'int', min: 1, show: STD,
    help: 'n_kv = n_q: MHA, n_kv = 1: MQA, otherwise GQA' },
  { key: 'd_h', sym: 'd_h', label: 'Head dim', group: 'Attention', type: 'int', min: 1, show: STD },
  { key: 'q_lora', sym: 'q_lora', label: 'Q compression rank (0 = none)', group: 'Attention', type: 'int', min: 0, show: MLA, optional: true },
  { key: 'kv_lora', sym: 'kv_lora', label: 'KV compression rank', group: 'Attention', type: 'int', min: 1, show: MLA, optional: true },
  { key: 'd_nope', sym: 'd_nope', label: 'Q/K head dim without RoPE', group: 'Attention', type: 'int', min: 0, show: MLA, optional: true },
  { key: 'd_rope', sym: 'd_rope', label: 'Q/K head dim with RoPE', group: 'Attention', type: 'int', min: 0, show: MLA, optional: true },
  { key: 'd_v', sym: 'd_v', label: 'V head dim', group: 'Attention', type: 'int', min: 1, show: MLA, optional: true },
  { key: 'qkv_bias', label: 'Q/K/V bias', group: 'Attention', type: 'bool', show: STD },
  { key: 'o_bias', label: 'Output proj. bias', group: 'Attention', type: 'bool' },
  { key: 'qk_norm', label: 'QK-norm', group: 'Attention', type: 'select', show: STD,
    options: [['none', 'none'], ['per_head', 'per head (d_h)'], ['full', 'full projection']] },
  { key: 'q_scale', sym: 'q_scale', label: 'Scores divided by √ of (0 = head dim)', group: 'Attention', type: 'int', min: 0, show: STD, optional: true },
  { key: 'L_norope', sym: 'L_norope', label: 'Attention layers without RoPE', group: 'Attention', type: 'int', min: 0, show: (a) => a.pos === 'rope' && a.attn !== 'mla', optional: true },
  { key: 'rope_dim', sym: 'rope_dim', label: 'RoPE dims per head (0 = all)', group: 'Attention', type: 'int', min: 0, show: (a) => a.pos === 'rope' && a.attn !== 'mla', optional: true },
  { key: 'W', sym: 'W', label: 'Sliding window (0 = none)', group: 'Attention', type: 'int', min: 0 },
  { key: 'L_swa', sym: 'L_swa', label: 'Sliding-window layers', group: 'Attention', type: 'int', min: 0 },
  { key: 'L_conv', sym: 'L_conv', label: 'Short-conv layers (instead of attention)', group: 'Attention', type: 'int', min: 0, optional: true },
  { key: 'k_conv', sym: 'k_conv', label: 'Conv kernel size', group: 'Attention', type: 'int', min: 1, show: (a) => a.L_conv > 0, optional: true },

  { key: 'mlp', label: 'MLP type', group: 'MLP / MoE', type: 'select',
    options: [['gated', 'gated (GLU), 3 matrices'], ['standard', 'standard, 2 matrices']] },
  { key: 'act', label: 'Activation', group: 'MLP / MoE', type: 'select', optional: true,
    options: [['silu', 'SiLU (Swish)'], ['gelu', 'GELU'], ['relu', 'ReLU']] },
  { key: 'ff', sym: 'ff', label: 'Dense MLP size', group: 'MLP / MoE', type: 'int', min: 1 },
  { key: 'mlp_bias', label: 'MLP bias', group: 'MLP / MoE', type: 'bool' },
  { key: 'E', sym: 'E', label: 'Experts (0 = dense)', group: 'MLP / MoE', type: 'int', min: 0 },
  { key: 'k', sym: 'k', label: 'Active experts per token', group: 'MLP / MoE', type: 'int', min: 0, show: MOE },
  { key: 'ff_e', sym: 'ff_e', label: 'Expert MLP size', group: 'MLP / MoE', type: 'int', min: 0, show: MOE },
  { key: 'S', sym: 'S', label: 'Shared experts', group: 'MLP / MoE', type: 'int', min: 0, show: MOE },
  { key: 'ff_s', sym: 'ff_s', label: 'Shared expert MLP size', group: 'MLP / MoE', type: 'int', min: 0, show: MOE },
  { key: 'L_moe', sym: 'L_moe', label: 'MoE layers', group: 'MLP / MoE', type: 'int', min: 0, show: MOE },
  { key: 'router_bias', label: 'Router bias (E per layer)', group: 'MLP / MoE', type: 'bool', show: MOE, optional: true },
];

export const DEFAULT_ARCH = {
  name: 'Custom', V: 32000, d: 4096, L: 32, P: 4096,
  attn: 'std', n_q: 32, n_kv: 8, d_h: 128, q_lora: 0, kv_lora: 512, d_nope: 128, d_rope: 64, d_v: 128,
  qkv_bias: false, o_bias: false, qk_norm: 'none', W: 0, L_swa: 0, L_conv: 0, k_conv: 3,
  mlp: 'gated', act: 'silu', ff: 14336, mlp_bias: false, E: 0, k: 0, ff_e: 0, S: 0, ff_s: 0, L_moe: 0, router_bias: false,
  norm: 'rmsnorm', N_norm: 2, norm_pos: 'pre', pos: 'rope', tie: false, n_mtp: 0,
  scaling: 'none', q_scale: 0, L_norope: 0, parallel: false, head_bias: false, rope_dim: 0,
};

export const SELECT_VALUES = Object.fromEntries(FIELDS.filter((f) => f.type === 'select').map((f) => [f.key, f.options.map(([v]) => v)]));
export const MAX_INT = 1e12;

// Untrusted text (names from configs, pasted specs): a plain string, no control characters, bounded length.
export function cleanText(s, fallback, max = 120) {
  if (typeof s !== 'string') return fallback;
  const t = s.replace(/[\u0000-\u001f\u007f]/g, ' ').trim().slice(0, max);
  return t || fallback;
}

// Fill missing keys and coerce every field to its own type and range. It never looks at other
// fields, so a value is stored exactly as typed; limits between fields apply in effectiveArch.
export function normalizeArch(a) {
  const src = a && typeof a === 'object' ? a : {};
  const out = { name: cleanText(src.name, DEFAULT_ARCH.name) };
  for (const f of FIELDS) {
    const v = src[f.key] ?? DEFAULT_ARCH[f.key];
    if (f.type === 'int') {
      const n = Math.round(Number(v));
      out[f.key] = Number.isFinite(n) ? Math.min(MAX_INT, Math.max(0, n)) : DEFAULT_ARCH[f.key];
    } else if (f.type === 'bool') {
      out[f.key] = typeof v === 'boolean' ? v : Boolean(v);
    } else {
      out[f.key] = SELECT_VALUES[f.key].includes(v) ? v : DEFAULT_ARCH[f.key];
    }
  }
  return out;
}

// The architecture the formulas use: field minimums and limits between fields applied,
// each change explained in `notes`. The stored (typed) values are left untouched.
export function effectiveArch(a) {
  const e = { ...DEFAULT_ARCH, ...a };
  const notes = [];
  for (const f of FIELDS) {
    if (f.type === 'int' && f.min && e[f.key] < f.min && (!f.show || f.show(e))) {
      notes.push(msg('{sym} = {v} is below its minimum: {min} is used.', { sym: f.sym, v: e[f.key], min: f.min }));
      e[f.key] = f.min;
    }
  }
  if (e.attn === 'mla') {
    // MLA has no KV heads of its own (every head gets its K and V from the latent) and no Q/K/V bias or QK-norm.
    e.n_kv = e.n_q;
    e.d_h = e.d_nope + e.d_rope;
    e.qkv_bias = false;
    e.qk_norm = 'none';
    e.q_scale = 0;
    e.L_norope = 0;
    e.rope_dim = 0;
  } else if (e.n_kv > e.n_q) {
    notes.push(msg('n_kv = {n_kv} is more than n_q = {n_q}: n_kv = n_q is used.', e));
    e.n_kv = e.n_q;
  } else if (e.n_q % e.n_kv) {
    notes.push(msg('n_q = {n_q} is not a multiple of n_kv = {n_kv}: query heads do not split evenly into groups.', e));
  }
  if (e.E === 0) {
    e.k = 0;
    e.L_moe = 0;
  } else {
    if (e.k > e.E) { notes.push(msg('k = {k} is more than E = {E}: k = E is used.', e)); e.k = e.E; }
    if (e.L_moe > e.L) { notes.push(msg('L_moe = {L_moe} is more than L = {L}: L_moe = L is used.', e)); e.L_moe = e.L; }
    if (e.L_moe === 0) notes.push(msg('E > 0 but L_moe = 0: every layer uses the dense MLP.'));
    else {
      if (e.k === 0) notes.push(msg('k = 0: no expert is active for a token.'));
      if (e.ff_e === 0) notes.push(msg('ff_e = 0: the experts have no parameters.'));
    }
  }
  if (e.L_conv > e.L) {
    notes.push(msg('L_conv = {L_conv} is more than L = {L}: L_conv = L is used.', e));
    e.L_conv = e.L;
  }
  if (e.E === 0) e.router_bias = false;
  if (e.N_norm > 4) notes.push(msg('N_norm = {N_norm}: the diagrams have a place for at most 4 norms per layer.', e));
  if (e.parallel && ((e.L_conv > 0 && e.L_conv < e.L) || (e.L_moe > 0 && e.L_moe < e.L))) {
    notes.push(msg('Attention and MLP in parallel need layers of one kind: they are counted the same, but drawn one after the other.'));
    e.parallel = false;
  }
  if (e.pos !== 'rope' || e.rope_dim >= e.d_h) e.rope_dim = 0; // the whole head
  if (e.pos !== 'rope') e.L_norope = 0;
  else if (e.L_norope > e.L - e.L_conv) {
    notes.push(msg('L_norope = {L_norope} is more than the {n} attention layers: L_norope = {n} is used.', { ...e, n: e.L - e.L_conv }));
    e.L_norope = e.L - e.L_conv;
  }
  if (e.W === 0) {
    if (e.L_swa > 0) notes.push(msg('W = 0: no sliding window, so L_swa = {L_swa} is ignored.', e));
    e.L_swa = 0;
  } else if (e.L_swa > e.L - e.L_conv) {
    notes.push(msg('L_swa = {L_swa} is more than the {n} attention layers: L_swa = {n} is used.', { ...e, n: e.L - e.L_conv }));
    e.L_swa = e.L - e.L_conv;
  }
  return { arch: e, notes };
}

// Families the calculator cannot express, by Hugging Face model_type. One list for the model picker
// (hub.js, which also matches repo tags) and the loader: hybrid linear-attention or state-space
// layers, per-layer embeddings, MLA variants with extra modules. Supported on purpose: MLA (deepseek_v2,
// deepseek_v3, kimi_k2) and short convolutions (lfm2, lfm2_moe).
export const UNSUPPORTED_TYPES = /^(deepseek_v(?!2$|3$)\w*|kimi(?!_k2$)\w*|mamba\w*|falcon_mamba|falcon_h1|jamba|zamba\w*|bamba|rwkv\w*|xlstm|nemotron_h|plamo2|qwen3_next|qwen3_5\w*|lfm(?!2$|2_moe$)\w*|recurrent_gemma|gemma(?:3n|4)\w*|longcat\w*)$/;
// The same families by general.architecture in a GGUF header, where llama.cpp spells them differently.
// State-space models are also caught by their tensor names.
export const UNSUPPORTED_GGUF = /^(deepseek(?!2)\d\w*|kimi-.*|gemma(?:3n|4).*|qwen3next|qwen35\w*|falcon-h1|nemotron_h\w*|plamo2|lfm(?!2$|2moe$)\w*|mamba\w*|a?rwkv\w*|jamba|longcat.*)$/;
const MLA_TYPES = new Set(['deepseek_v2', 'deepseek_v3', 'kimi_k2']);
const CONV_TYPES = new Set(['lfm2', 'lfm2_moe']);
// Granite 4.0 shares one model_type between hybrids (-h-: Mamba layers) and pure-attention models.
export function unsupportedListing(mt, name) {
  if (mt === 'granitemoehybrid') return /-h-/i.test(name);
  return Boolean(mt) && UNSUPPORTED_TYPES.test(mt);
}

export function unsupportedReason(mt, list = UNSUPPORTED_TYPES) {
  if (!mt || !list.test(mt)) return null;
  if (/^gemma/.test(mt)) return ['{mt}: this Gemma generation changes norms, attention scaling or embeddings in ways the calculator does not model yet.', { mt }];
  if (/^(deepseek|kimi|longcat)/.test(mt)) return ['{mt}: this attention variant (extra modules on top of MLA, or linear attention) is not supported yet.', { mt }];
  return ['{mt}: not a pure Transformer (hybrid, state-space, convolution or per-layer-embedding layers), not supported.', { mt }];
}

// Families whose HF config class defaults tie_word_embeddings to false.
const UNTIED_BY_DEFAULT = new Set([
  'llama', 'mistral', 'mixtral', 'qwen2', 'qwen2_moe', 'qwen3', 'qwen3_moe', 'phi3', 'olmo', 'olmo2', 'olmo3', 'exaone4',
  'smollm3', 'gpt_neox', 'granite', 'starcoder2', 'gptj', 'codegen', 'phi', 'stablelm',
]);
const STANDARD_MLP = new Set(['gpt2', 'gpt_neox', 'opt', 'gpt_bigcode', 'gptj', 'starcoder2', 'codegen', 'phi', 'falcon']);
const GATED_MLP = new Set([
  'llama', 'mistral', 'mixtral', 'qwen2', 'qwen2_moe', 'qwen3', 'qwen3_moe', 'phi3', 'olmo', 'olmo2', 'olmo3', 'exaone4',
  'smollm3', 'gemma', 'gemma2', 'gemma3', 'gemma3_text', 'granite', 'granitemoehybrid', 'cohere', 'cohere2', 'stablelm',
]);

// What the diagrams leave out or simplify, said for both config.json and GGUF imports.
export const NOTES = {
  qkNormPerHead: () => msg('QK-norm: every head has a LayerNorm with its own weights; the graph draws one norm over all heads, with the same number of weights.'),
  yarn: () => msg('YaRN also multiplies the attention scores by a constant, which the operation graph does not draw.'),
  olmoNorm: () => msg('The norms of the first OLMo have no weights. The calculator has no such norm, so the count is slightly too high, and the diagrams do not show the norms as they are.'),
  sharedGate: () => msg('The sigmoid gate on the shared expert (d values per MoE layer) is not counted and not drawn.'),
  granite: () => msg('Granite multiplies the embedding, attention scores, residual adds and logits by constants, which the operation graph does not draw.'),
};

// Convert a Hugging Face config.json into the calculator's architecture.
// Returns { arch, warnings }. Throws for architectures the calculator cannot express.
export function fromHFConfig(raw, name) {
  const warnings = [];
  let c = raw.text_config ? { ...raw.text_config, model_type: raw.text_config.model_type ?? raw.model_type } : raw;
  if (raw.text_config) warnings.push(msg('Multimodal config: only the text model (text_config) is counted.'));
  // Falcon before it joined Transformers: same model, older names (7B, then 40B).
  if (c.model_type === 'RefinedWebModel') c = { ...c, model_type: 'falcon' };
  if (c.model_type === 'RefinedWeb') c = { ...c, model_type: 'falcon', new_decoder_architecture: true, num_kv_heads: c.num_kv_heads ?? c.n_head_kv };
  // model_type is untrusted text (pasted configs): bounded before it appears in any message.
  const mt = cleanText(typeof c.model_type === 'string' ? c.model_type : '', '');

  const why = unsupportedReason(mt);
  if (why) throw new LocError(...why);
  const isMla = MLA_TYPES.has(mt);
  const isConv = CONV_TYPES.has(mt);
  if (c.kv_lora_rank != null && !isMla) throw new LocError('{mt}: multi-head latent attention (MLA) is not supported for this family yet.', { mt });
  const ATTN_LAYERS = ['full_attention', 'sliding_attention', 'attention', ...(isConv ? ['conv'] : [])];
  if (Array.isArray(c.layer_types) && c.layer_types.some((t) => !ATTN_LAYERS.includes(t))) {
    throw new LocError('{mt}: hybrid layers ({types}) are not supported.', { mt, types: cleanText([...new Set(c.layer_types)].join(', '), '?') });
  }

  const pick = (...keys) => { for (const k of keys) if (c[k] != null) return c[k]; return undefined; };
  const posInt = (v) => (Number.isInteger(v) && v > 0 ? v : 0);
  const d = pick('hidden_size', 'n_embd', 'd_model');
  const L = pick('num_hidden_layers', 'n_layer', 'num_layers');
  const n_q = pick('num_attention_heads', 'n_head');
  const V = pick('vocab_size');
  if (!d || !L || !n_q || !V) throw new LocError('Config lacks hidden_size, num_hidden_layers, num_attention_heads or vocab_size.');

  // GPT-BigCode (StarCoder) and the first Falcon design use multi-query attention unless multi_query is false.
  const isFalcon = mt === 'falcon';
  const oneKV = mt === 'gpt_bigcode' ? c.multi_query !== false : isFalcon && c.multi_query !== false && !c.new_decoder_architecture;
  const n_kv = oneKV ? 1 : mt === 'gpt_bigcode' ? n_q : pick('num_key_value_heads', 'num_kv_heads') ?? (mt === 'stablelm' ? 32 : n_q);
  const d_h = pick('head_dim') ?? Math.round(d / n_q);
  let P = pick('max_position_embeddings', 'n_positions', 'n_ctx') ?? 4096;
  // OPT's learned position table has two extra rows (an offset of 2).
  if (mt === 'opt') {
    P += 2;
    warnings.push(msg('OPT: the learned position table has max_position_embeddings + 2 rows, so P = {P}.', { P }));
    if (c.word_embed_proj_dim && c.word_embed_proj_dim !== d) warnings.push(msg('OPT: project_in / project_out (word_embed_proj_dim ≠ hidden_size) are not counted.'));
  }

  // A multimodal config may set tie_word_embeddings at the top level only.
  let tie = c.tie_word_embeddings ?? raw.tie_word_embeddings;
  if (tie == null) {
    tie = !UNTIED_BY_DEFAULT.has(mt);
    if (!UNTIED_BY_DEFAULT.has(mt) && !/^gemma|^gpt2$|^opt$|^lfm2|^falcon$|^cohere2?$/.test(mt)) {
      warnings.push(msg('tie_word_embeddings not set: assumed {tie} (Transformers default).', { tie }));
    }
  }

  let mlp = 'gated';
  if (STANDARD_MLP.has(mt)) mlp = 'standard';
  else if (!GATED_MLP.has(mt) && !isMla && !isConv) warnings.push(msg('Unknown family "{mt}": assumed gated MLP (3 matrices). Check the MLP type.', { mt }));

  const isGpt2 = mt === 'gpt2' || mt === 'gpt_bigcode';
  const isOpt = mt === 'opt';
  const isNeox = mt === 'gpt_neox';
  // Granite 4.0 puts its dense MLP in shared_intermediate_size when it has no experts.
  const graniteDense = mt === 'granitemoehybrid' && !pick('num_local_experts');
  let ff = (graniteDense ? c.shared_intermediate_size : undefined)
    // Falcon, GPT-J and CodeGen do not read intermediate_size.
    ?? (isFalcon ? c.ffn_hidden_size : /^(gptj|codegen)$/.test(mt) ? c.n_inner : pick('intermediate_size', 'n_inner', 'ffn_dim')) ?? 4 * d;
  // LFM2 derives its MLP width from block_ff_dim: 2/3 of it, times a multiplier, rounded up to a multiple.
  if (mt === 'lfm2' && c.block_ff_dim) {
    ff = c.block_ff_dim;
    if (c.block_auto_adjust_ff_dim) {
      ff = Math.floor((2 * ff) / 3);
      if (c.block_ffn_dim_multiplier) ff = Math.floor(c.block_ffn_dim_multiplier * ff);
      const m = posInt(c.block_multiple_of) || 1;
      ff = m * Math.ceil(ff / m);
    }
  }
  // Activation: names the GLU variant (SwiGLU, GeGLU); it does not change the counts.
  const actName = String(pick('hidden_act', 'hidden_activation', 'activation_function', 'activation') ?? (isFalcon ? 'gelu' : 'silu')).toLowerCase();
  const act = /gelu/.test(actName) ? 'gelu' : /relu/.test(actName) ? 'relu' : 'silu';

  // Biases.
  let qkv_bias = Boolean(c.attention_bias);
  let o_bias = Boolean(c.attention_bias);
  let mlp_bias = Boolean(c.mlp_bias);
  if (mt === 'qwen2' || mt === 'qwen2_moe') { qkv_bias = true; o_bias = false; }
  if (mt === 'gptj' || mt === 'codegen') mlp_bias = true;
  if (isFalcon) qkv_bias = o_bias = mlp_bias = Boolean(c.bias);
  if (mt === 'stablelm') { qkv_bias = Boolean(c.use_qkv_bias); o_bias = false; }
  if (isGpt2 || isNeox || mt === 'phi' || (isOpt && c.enable_bias !== false)) { qkv_bias = true; o_bias = true; mlp_bias = true; }
  if (isNeox && c.attention_bias === false) qkv_bias = o_bias = false;

  const head_bias = /^(gptj|codegen|phi)$/.test(mt);

  // Attention and MLP side by side on one input.
  const parallel = /^(gptj|codegen|phi|cohere2?)$/.test(mt) || (isNeox && c.use_parallel_residual !== false)
    || (isFalcon && c.parallel_attn !== false) || (mt === 'stablelm' && c.use_parallel_residual === true);

  // Norms. A parallel block has one norm for both, except GPT-NeoX and Falcon's second design (one each).
  const norm = isGpt2 || isNeox || isOpt || isFalcon || /^(gptj|codegen|phi|stablelm)$/.test(mt) ? 'layernorm' : /^cohere2?$/.test(mt) ? 'layernorm_w' : 'rmsnorm';
  const ownNorms = isNeox || (isFalcon && Boolean(c.new_decoder_architecture) && (c.num_ln_in_parallel_attn ?? 2) === 2);
  const N_norm = /^gemma[23]/.test(mt) ? 4 : parallel && !ownNorms ? 1 : 2;
  // OLMo 2/3 and EXAONE 4 normalize the output of attention and MLP instead of their input.
  const norm_pos = /^(olmo[23]|exaone4)/.test(mt) ? 'post' : 'pre';
  let qk_norm = 'none';
  if (mt === 'qwen3' || mt === 'qwen3_moe' || mt === 'gemma3' || mt === 'gemma3_text' || mt === 'exaone4' || isConv) qk_norm = 'per_head';
  if (mt === 'olmo2' || mt === 'olmo3') qk_norm = 'full';
  if (mt === 'olmo') warnings.push(NOTES.olmoNorm());
  // One norm per head, each with its own weights: as many weights as a norm over the full projection.
  if ((mt === 'stablelm' && c.qk_layernorm) || (/^cohere2?$/.test(mt) && c.use_qk_norm)) {
    qk_norm = 'full';
    warnings.push(NOTES.qkNormPerHead());
  }
  if (mt === 'phi' && c.qk_layernorm) warnings.push(msg('QK-norm (qk_layernorm) is not counted.'));

  const pos = isGpt2 || isOpt ? 'learned' : 'rope';
  if (isFalcon && c.alibi) warnings.push(msg('ALiBi positions (a bias on the attention scores) are not supported: the diagrams show RoPE. The counts are not affected.'));

  // RoPE on the first values of each head only: as a share of the head, or as a number of values.
  const share = isNeox ? c.rotary_pct ?? c.rope_parameters?.partial_rotary_factor ?? 0.25
    : mt === 'phi' || mt === 'stablelm' ? c.partial_rotary_factor ?? c.rope_parameters?.partial_rotary_factor ?? (mt === 'phi' ? 0.5 : 0.25) : 1;
  const rope_dim = mt === 'gptj' || mt === 'codegen' ? posInt(c.rotary_dim === undefined ? 64 : c.rotary_dim) : share > 0 && share < 1 ? Math.floor(d_h * share) : 0;

  // SmolLM3 skips RoPE in some layers: a 0 in no_rope_layers, by default every 4th layer.
  let L_norope = 0;
  if (mt === 'smollm3') {
    L_norope = Array.isArray(c.no_rope_layers) ? c.no_rope_layers.filter((x) => !x).length
      : Math.floor(L / (posInt(c.no_rope_layer_interval) || 4)) || 0;
  }

  // Constant multipliers: no parameters, but they are steps of the forward pass.
  const scaling = /^cohere2?$/.test(mt) && c.logit_scale !== 1 ? 'logits' : mt === 'gemma2' ? 'caps' : /^gemma(3|3_text)?$/.test(mt) ? 'emb' : 'none';
  const q_scale = /^gemma[23]/.test(mt) && posInt(c.query_pre_attn_scalar) !== d_h ? posInt(c.query_pre_attn_scalar) : 0;
  const rs = c.rope_scaling ?? c.rope_parameters;
  if (isMla && Number(rs?.mscale_all_dim) > 0 && Number(rs.factor) > 1) {
    warnings.push(NOTES.yarn());
  }
  if (/^granite/.test(mt)) warnings.push(NOTES.granite());

  // Sliding-window attention.
  let W = 0;
  let L_swa = 0;
  const sw = pick('sliding_window');
  if (sw && sw < P) {
    if (Array.isArray(c.layer_types)) {
      L_swa = c.layer_types.filter((t) => t === 'sliding_attention').length;
    } else if (c.sliding_window_pattern || mt === 'cohere2') {
      L_swa = L - Math.floor(L / (posInt(c.sliding_window_pattern) || 4));
    } else if (/^qwen2/.test(mt) && c.max_window_layers != null) {
      // Qwen2: layers from max_window_layers on use the window, and only with use_sliding_window.
      L_swa = c.use_sliding_window ? Math.max(0, L - c.max_window_layers) : 0;
    } else if (mt === 'gemma2') {
      L_swa = Math.ceil(L / 2);
    } else if (c.use_sliding_window !== false) {
      L_swa = L;
    }
    if (L_swa > 0) W = sw;
  }

  // Command R7B (Cohere 2) rotates Q and K only in its sliding-window layers.
  if (mt === 'cohere2') L_norope = Array.isArray(c.layer_types) ? c.layer_types.filter((x) => x === 'full_attention').length : Math.floor(L / (posInt(c.sliding_window_pattern) || 4));
  // EXAONE 4 does the same, but only in the models with a window (32B).
  if (mt === 'exaone4' && L_swa > 0) L_norope = L - L_swa;

  // Short convolutions (LFM2): layers listed as "conv" in layer_types, or all but full_attn_idxs.
  let L_conv = 0;
  let k_conv = 3;
  if (isConv) {
    if (Array.isArray(c.layer_types)) L_conv = c.layer_types.filter((t) => t === 'conv').length;
    else if (Array.isArray(c.full_attn_idxs)) L_conv = Math.max(0, L - new Set(c.full_attn_idxs.filter((i) => Number.isInteger(i) && i >= 0 && i < L)).size);
    k_conv = posInt(c.conv_L_cache) || 3;
    if (c.conv_bias) warnings.push(msg('Short-conv biases are not counted.'));
  }

  // Multi-head latent attention (DeepSeek V2/V3, Kimi K2): K and V come from one compressed latent.
  const mla = isMla ? {
    attn: 'mla', q_lora: posInt(c.q_lora_rank), kv_lora: c.kv_lora_rank,
    d_nope: c.qk_nope_head_dim, d_rope: c.qk_rope_head_dim, d_v: c.v_head_dim,
  } : {};
  const n_mtp = isMla ? posInt(c.num_nextn_predict_layers) : 0;

  // Mixture of experts.
  let E = pick('num_local_experts', 'num_experts', 'n_routed_experts') ?? 0;
  let k = E ? pick('num_experts_per_tok', 'top_k') ?? 0 : 0;
  let ff_e = 0;
  let S = 0;
  let ff_s = 0;
  let L_moe = 0;
  let router_bias = false;
  if (E) {
    if (isMla) {
      // The first first_k_dense_replace layers are dense; after them every moe_layer_freq-th layer is MoE.
      ff_e = c.moe_intermediate_size ?? ff;
      const fk = Math.max(0, Math.min(L, posInt(c.first_k_dense_replace)));
      const freq = posInt(c.moe_layer_freq) || 1;
      L_moe = Number.isFinite(L) && L > fk ? Math.floor((L - 1) / freq) - Math.ceil(fk / freq) + 1 : 0;
      S = posInt(c.n_shared_experts);
      ff_s = S ? ff_e : 0;
      // noaux_tc routing keeps a per-expert score bias as a parameter (e_score_correction_bias).
      router_bias = c.topk_method === 'noaux_tc';
    } else if (mt === 'lfm2_moe') {
      ff_e = c.moe_intermediate_size ?? ff;
      L_moe = Math.max(0, L - Math.min(L, posInt(c.num_dense_layers)));
      // LFM2's expert bias is a buffer: not in safetensors (GGUF stores it, see gguf.js).
    } else if (mt === 'mixtral') {
      ff_e = ff;
      L_moe = L;
    } else {
      ff_e = pick('moe_intermediate_size') ?? ff;
      // Counted with arithmetic, not a loop over L: L comes from untrusted input and is not bounded yet.
      const step = Number.isInteger(c.decoder_sparse_step) && c.decoder_sparse_step >= 1 ? c.decoder_sparse_step : 1;
      const sparse = (i) => Number.isInteger(i) && i >= 0 && i < L && (i + 1) % step === 0;
      const dense = new Set(Array.isArray(c.mlp_only_layers) ? c.mlp_only_layers.filter(sparse) : []);
      L_moe = Number.isFinite(L) && L > 0 ? Math.floor(L / step) - dense.size : 0;
    }
    if (c.shared_expert_intermediate_size) {
      S = 1;
      ff_s = c.shared_expert_intermediate_size;
      warnings.push(NOTES.sharedGate());
    }
    if (c.router_bias || mt === 'gpt_oss') warnings.push(msg('Router and expert biases are not counted.'));
  }

  const arch = normalizeArch({
    name: cleanText(name ?? c._name_or_path ?? mt, 'Imported'),
    V, d, L, P, n_q, n_kv, d_h, qkv_bias, o_bias, qk_norm, W, L_swa, L_conv, k_conv, ...mla,
    mlp, act, ff, mlp_bias, E, k, ff_e, S, ff_s, L_moe, router_bias, norm, N_norm, norm_pos, pos, tie, n_mtp, scaling, q_scale, L_norope, parallel, head_bias, rope_dim,
  });
  return { arch, warnings, multimodal: Boolean(raw.text_config) };
}

// Explain a known gap between our count and the Hub's safetensors count.
// Returns { note, unexplained }: `unexplained` is the difference left over, 0 if none.
export function explainHFCount(arch, hf, ours, { multimodal = false } = {}) {
  if (hf == null || hf === ours) return { note: null, unexplained: 0 };
  if (multimodal && hf > ours) {
    return { note: msg('the Hub count covers the whole multimodal model: P_hf − P_total = {gap} parameters sit outside the text model (vision encoder, projector)', { gap: hf - ours }), unexplained: 0 };
  }
  if (arch.tie && hf - ours === arch.V * arch.d) {
    return { note: msg('safetensors stores the tied LM head as its own tensor: P_hf = P_total + V · d'), unexplained: 0 };
  }
  if (arch.attn === 'mla' && hf - ours === arch.L * arch.d_rope) {
    return { note: msg('safetensors also stores a RoPE inv_freq buffer of d_rope values per layer, which is not a parameter'), unexplained: 0 };
  }
  if (hf - ours === arch.L * arch.P * arch.P) {
    return { note: msg('safetensors also stores L causal-mask buffers of P × P values, which are not parameters'), unexplained: 0 };
  }
  if (arch.rope_dim > 0 && hf - ours === arch.L * (arch.P * arch.P + Math.floor(arch.rope_dim / 2))) {
    return { note: msg('safetensors also stores causal-mask buffers (P × P) and RoPE inv_freq buffers for every layer, which are not parameters'), unexplained: 0 };
  }
  return { note: null, unexplained: hf - ours };
}
