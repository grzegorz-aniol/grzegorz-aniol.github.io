import { msg, LocError } from './i18n.js';

// Architecture description used by the calculator, and conversion from a
// Hugging Face config.json. Only decoder-only Transformers are supported.

// Form fields. `sym` is the symbol used in formulas.
export const FIELDS = [
  { key: 'V', sym: 'V', label: 'Vocabulary size', group: 'Dimensions', type: 'int', min: 1 },
  { key: 'd', sym: 'd', label: 'Hidden size', group: 'Dimensions', type: 'int', min: 1 },
  { key: 'L', sym: 'L', label: 'Layers', group: 'Dimensions', type: 'int', min: 1 },
  { key: 'P', sym: 'P', label: 'Max context (positions)', group: 'Dimensions', type: 'int', min: 1 },

  { key: 'n_q', sym: 'n_q', label: 'Query heads', group: 'Attention', type: 'int', min: 1 },
  { key: 'n_kv', sym: 'n_kv', label: 'KV heads', group: 'Attention', type: 'int', min: 1,
    help: 'n_kv = n_q: MHA, n_kv = 1: MQA, otherwise GQA' },
  { key: 'd_h', sym: 'd_h', label: 'Head dim', group: 'Attention', type: 'int', min: 1 },
  { key: 'qkv_bias', label: 'Q/K/V bias', group: 'Attention', type: 'bool' },
  { key: 'o_bias', label: 'Output proj. bias', group: 'Attention', type: 'bool' },
  { key: 'qk_norm', label: 'QK-norm', group: 'Attention', type: 'select',
    options: [['none', 'none'], ['per_head', 'per head (d_h)'], ['full', 'full projection']] },
  { key: 'W', sym: 'W', label: 'Sliding window (0 = none)', group: 'Attention', type: 'int', min: 0 },
  { key: 'L_swa', sym: 'L_swa', label: 'Sliding-window layers', group: 'Attention', type: 'int', min: 0 },

  { key: 'mlp', label: 'MLP type', group: 'MLP / MoE', type: 'select',
    options: [['gated', 'gated (SwiGLU / GeGLU), 3 matrices'], ['standard', 'standard, 2 matrices']] },
  { key: 'ff', sym: 'ff', label: 'Dense MLP size', group: 'MLP / MoE', type: 'int', min: 1 },
  { key: 'mlp_bias', label: 'MLP bias', group: 'MLP / MoE', type: 'bool' },
  { key: 'E', sym: 'E', label: 'Experts (0 = dense)', group: 'MLP / MoE', type: 'int', min: 0 },
  { key: 'k', sym: 'k', label: 'Active experts per token', group: 'MLP / MoE', type: 'int', min: 0 },
  { key: 'ff_e', sym: 'ff_e', label: 'Expert MLP size', group: 'MLP / MoE', type: 'int', min: 0 },
  { key: 'S', sym: 'S', label: 'Shared experts', group: 'MLP / MoE', type: 'int', min: 0 },
  { key: 'ff_s', sym: 'ff_s', label: 'Shared expert MLP size', group: 'MLP / MoE', type: 'int', min: 0 },
  { key: 'L_moe', sym: 'L_moe', label: 'MoE layers', group: 'MLP / MoE', type: 'int', min: 0 },

  { key: 'norm', label: 'Norm type', group: 'Other', type: 'select',
    options: [['rmsnorm', 'RMSNorm (weight)'], ['layernorm', 'LayerNorm (weight + bias)']] },
  { key: 'N_norm', sym: 'N_norm', label: 'Norms per layer', group: 'Other', type: 'int', min: 0 },
  { key: 'pos', label: 'Positions', group: 'Other', type: 'select',
    options: [['rope', 'RoPE (no parameters)'], ['learned', 'learned (P × d)']] },
  { key: 'tie', label: 'Tied embedding / LM head', group: 'Other', type: 'bool' },
];

export const DEFAULT_ARCH = {
  name: 'Custom', V: 32000, d: 4096, L: 32, P: 4096,
  n_q: 32, n_kv: 8, d_h: 128, qkv_bias: false, o_bias: false, qk_norm: 'none', W: 0, L_swa: 0,
  mlp: 'gated', ff: 14336, mlp_bias: false, E: 0, k: 0, ff_e: 0, S: 0, ff_s: 0, L_moe: 0,
  norm: 'rmsnorm', N_norm: 2, pos: 'rope', tie: false,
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
  const e = { ...a };
  const notes = [];
  for (const f of FIELDS) {
    if (f.type === 'int' && f.min && e[f.key] < f.min) {
      notes.push(msg('{sym} = {v} is below its minimum: {min} is used.', { sym: f.sym, v: e[f.key], min: f.min }));
      e[f.key] = f.min;
    }
  }
  if (e.n_kv > e.n_q) {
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
  if (e.W === 0) {
    if (e.L_swa > 0) notes.push(msg('W = 0: no sliding window, so L_swa = {L_swa} is ignored.', e));
    e.L_swa = 0;
  } else if (e.L_swa > e.L) {
    notes.push(msg('L_swa = {L_swa} is more than L = {L}: L_swa = L is used.', e));
    e.L_swa = e.L;
  }
  return { arch: e, notes };
}

// Families the calculator cannot express, by Hugging Face model_type. One list for the model picker
// (hub.js, which also matches repo tags) and the loader: MLA, hybrid linear-attention or state-space
// layers, convolutions, per-layer embeddings.
export const UNSUPPORTED_TYPES = /^(deepseek_v[2-9]\w*|kimi\w*|mamba\w*|falcon_mamba|falcon_h1|jamba|zamba\w*|bamba|rwkv\w*|xlstm|nemotron_h|plamo2|qwen3_next|qwen3_5\w*|lfm\w*|recurrent_gemma|gemma3n\w*|longcat\w*)$/;
// Granite 4.0 shares one model_type between hybrids (-h-: Mamba layers) and pure-attention models.
export function unsupportedListing(mt, name) {
  if (mt === 'granitemoehybrid') return /-h-/i.test(name);
  return Boolean(mt) && UNSUPPORTED_TYPES.test(mt);
}

export function unsupportedReason(mt) {
  if (!mt || !UNSUPPORTED_TYPES.test(mt)) return null;
  if (/^(deepseek|kimi|longcat)/.test(mt)) return ['{mt}: multi-head latent attention (MLA) or a non-standard attention is not supported yet.', { mt }];
  return ['{mt}: not a pure Transformer (hybrid, state-space, convolution or per-layer-embedding layers), not supported.', { mt }];
}

// Families whose HF config class defaults tie_word_embeddings to false.
const UNTIED_BY_DEFAULT = new Set([
  'llama', 'mistral', 'mixtral', 'qwen2', 'qwen2_moe', 'qwen3', 'qwen3_moe', 'phi3', 'olmo', 'olmo2',
  'smollm3', 'gpt_neox', 'granite', 'starcoder2',
]);
const STANDARD_MLP = new Set(['gpt2', 'gpt_neox', 'opt', 'gpt_bigcode', 'gptj', 'starcoder2']);
const GATED_MLP = new Set([
  'llama', 'mistral', 'mixtral', 'qwen2', 'qwen2_moe', 'qwen3', 'qwen3_moe', 'phi3', 'olmo', 'olmo2',
  'smollm3', 'gemma', 'gemma2', 'gemma3', 'gemma3_text', 'granite', 'granitemoehybrid',
]);

// Convert a Hugging Face config.json into the calculator's architecture.
// Returns { arch, warnings }. Throws for architectures the calculator cannot express.
export function fromHFConfig(raw, name) {
  const warnings = [];
  const c = raw.text_config ? { ...raw.text_config, model_type: raw.text_config.model_type ?? raw.model_type } : raw;
  if (raw.text_config) warnings.push(msg('Multimodal config: only the text model (text_config) is counted.'));
  // model_type is untrusted text (pasted configs): bounded before it appears in any message.
  const mt = cleanText(typeof c.model_type === 'string' ? c.model_type : '', '');

  if (c.kv_lora_rank != null) throw new LocError('{mt}: multi-head latent attention (MLA) is not supported yet.', { mt });
  const why = unsupportedReason(mt);
  if (why) throw new LocError(...why);
  const ATTN_LAYERS = ['full_attention', 'sliding_attention', 'attention'];
  if (Array.isArray(c.layer_types) && c.layer_types.some((t) => !ATTN_LAYERS.includes(t))) {
    throw new LocError('{mt}: hybrid layers ({types}) are not supported.', { mt, types: cleanText([...new Set(c.layer_types)].join(', '), '?') });
  }

  const pick = (...keys) => { for (const k of keys) if (c[k] != null) return c[k]; return undefined; };
  const d = pick('hidden_size', 'n_embd', 'd_model');
  const L = pick('num_hidden_layers', 'n_layer', 'num_layers');
  const n_q = pick('num_attention_heads', 'n_head');
  const V = pick('vocab_size');
  if (!d || !L || !n_q || !V) throw new LocError('Config lacks hidden_size, num_hidden_layers, num_attention_heads or vocab_size.');

  // GPT-BigCode (StarCoder) uses multi-query attention unless multi_query is false.
  const n_kv = mt === 'gpt_bigcode' ? (c.multi_query === false ? n_q : 1) : pick('num_key_value_heads', 'num_kv_heads') ?? n_q;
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
    if (!UNTIED_BY_DEFAULT.has(mt) && !/^gemma|^gpt2$|^opt$/.test(mt)) {
      warnings.push(msg('tie_word_embeddings not set: assumed {tie} (Transformers default).', { tie }));
    }
  }

  let mlp = 'gated';
  if (STANDARD_MLP.has(mt)) mlp = 'standard';
  else if (!GATED_MLP.has(mt)) warnings.push(msg('Unknown family "{mt}": assumed gated MLP (3 matrices). Check the MLP type.', { mt }));

  const isGpt2 = mt === 'gpt2' || mt === 'gpt_bigcode';
  const isOpt = mt === 'opt';
  const isNeox = mt === 'gpt_neox';
  // Granite 4.0 puts its dense MLP in shared_intermediate_size when it has no experts.
  const graniteDense = mt === 'granitemoehybrid' && !pick('num_local_experts');
  let ff = (graniteDense ? c.shared_intermediate_size : undefined) ?? pick('intermediate_size', 'n_inner', 'ffn_dim') ?? 4 * d;

  // Biases.
  let qkv_bias = Boolean(c.attention_bias);
  let o_bias = Boolean(c.attention_bias);
  let mlp_bias = Boolean(c.mlp_bias);
  if (mt === 'qwen2' || mt === 'qwen2_moe') { qkv_bias = true; o_bias = false; }
  if (isGpt2 || isNeox || (isOpt && c.enable_bias !== false)) { qkv_bias = true; o_bias = true; mlp_bias = true; }

  // Norms.
  const norm = isGpt2 || isNeox || mt === 'opt' ? 'layernorm' : 'rmsnorm';
  const N_norm = /^gemma[23]/.test(mt) ? 4 : 2;
  let qk_norm = 'none';
  if (mt === 'qwen3' || mt === 'qwen3_moe' || mt === 'gemma3' || mt === 'gemma3_text') qk_norm = 'per_head';
  if (mt === 'olmo2') qk_norm = 'full';

  const pos = isGpt2 || isOpt ? 'learned' : 'rope';

  // Sliding-window attention.
  let W = 0;
  let L_swa = 0;
  const sw = pick('sliding_window');
  if (sw && sw < P) {
    if (Array.isArray(c.layer_types)) {
      L_swa = c.layer_types.filter((t) => t === 'sliding_attention').length;
    } else if (c.sliding_window_pattern) {
      L_swa = L - Math.floor(L / c.sliding_window_pattern);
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

  // Mixture of experts.
  let E = pick('num_local_experts', 'num_experts', 'n_routed_experts') ?? 0;
  let k = E ? pick('num_experts_per_tok', 'top_k') ?? 0 : 0;
  let ff_e = 0;
  let S = 0;
  let ff_s = 0;
  let L_moe = 0;
  if (E) {
    if (mt === 'mixtral') {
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
      warnings.push(msg('Shared-expert gate (d × 1 per layer) is not counted.'));
    }
    if (c.router_bias || mt === 'gpt_oss') warnings.push(msg('Router and expert biases are not counted.'));
  }

  const arch = normalizeArch({
    name: cleanText(name ?? c._name_or_path ?? mt, 'Imported'),
    V, d, L, P, n_q, n_kv, d_h, qkv_bias, o_bias, qk_norm, W, L_swa,
    mlp, ff, mlp_bias, E, k, ff_e, S, ff_s, L_moe, norm, N_norm, pos, tie,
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
  if (hf - ours === arch.L * arch.P * arch.P) {
    return { note: msg('safetensors also stores L causal-mask buffers of P × P values, which are not parameters'), unexplained: 0 };
  }
  return { note: null, unexplained: hf - ours };
}
