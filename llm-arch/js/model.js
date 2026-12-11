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

// Fill missing keys and coerce types, so a URL or a preset with fewer keys still works.
export function normalizeArch(a) {
  const out = { ...DEFAULT_ARCH, ...a };
  for (const f of FIELDS) {
    if (f.type === 'int') out[f.key] = Math.max(f.min ?? 0, Math.round(Number(out[f.key]) || 0));
    if (f.type === 'bool') out[f.key] = Boolean(out[f.key]);
  }
  if (out.E === 0) { out.k = 0; out.L_moe = 0; }
  out.L_moe = Math.min(out.L_moe, out.L);
  out.L_swa = out.W > 0 ? Math.min(out.L_swa, out.L) : 0;
  return out;
}

// Families whose HF config class defaults tie_word_embeddings to false.
const UNTIED_BY_DEFAULT = new Set([
  'llama', 'mistral', 'mixtral', 'qwen2', 'qwen2_moe', 'qwen3', 'qwen3_moe', 'phi3', 'olmo', 'olmo2',
  'smollm3', 'gpt_neox', 'granite', 'starcoder2',
]);
const STANDARD_MLP = new Set(['gpt2', 'gpt_neox', 'opt', 'gpt_bigcode', 'gptj', 'starcoder2']);
const GATED_MLP = new Set([
  'llama', 'mistral', 'mixtral', 'qwen2', 'qwen2_moe', 'qwen3', 'qwen3_moe', 'phi3', 'olmo', 'olmo2',
  'smollm3', 'gemma', 'gemma2', 'gemma3', 'gemma3_text', 'granite',
]);

// Convert a Hugging Face config.json into the calculator's architecture.
// Returns { arch, warnings }. Throws for architectures the calculator cannot express.
export function fromHFConfig(raw, name) {
  const warnings = [];
  const c = raw.text_config ? { ...raw.text_config, model_type: raw.text_config.model_type ?? raw.model_type } : raw;
  if (raw.text_config) warnings.push('Multimodal config: only the text model (text_config) is counted.');
  const mt = c.model_type ?? '';

  if (c.kv_lora_rank != null) throw new Error(`${mt}: multi-head latent attention (MLA) is not supported yet.`);
  if (Array.isArray(c.layer_types) && c.layer_types.some((t) => t !== 'full_attention' && t !== 'sliding_attention')) {
    throw new Error(`${mt}: hybrid layers (${[...new Set(c.layer_types)].join(', ')}) are not supported.`);
  }
  if (/mamba|jamba|rwkv|xlstm|falcon_h1|qwen3_next|lfm/.test(mt)) {
    throw new Error(`${mt}: not a pure Transformer, not supported.`);
  }

  const pick = (...keys) => { for (const k of keys) if (c[k] != null) return c[k]; return undefined; };
  const d = pick('hidden_size', 'n_embd', 'd_model');
  const L = pick('num_hidden_layers', 'n_layer', 'num_layers');
  const n_q = pick('num_attention_heads', 'n_head');
  const V = pick('vocab_size');
  if (!d || !L || !n_q || !V) throw new Error('Config lacks hidden_size, num_hidden_layers, num_attention_heads or vocab_size.');

  const n_kv = pick('num_key_value_heads', 'num_kv_heads') ?? n_q;
  const d_h = pick('head_dim') ?? Math.round(d / n_q);
  const P = pick('max_position_embeddings', 'n_positions', 'n_ctx') ?? 4096;

  let tie = c.tie_word_embeddings;
  if (tie == null) {
    tie = !UNTIED_BY_DEFAULT.has(mt);
    if (!UNTIED_BY_DEFAULT.has(mt) && !/^gemma|^gpt2$/.test(mt)) {
      warnings.push(`tie_word_embeddings not set: assumed ${tie} (Transformers default).`);
    }
  }

  let mlp = 'gated';
  if (STANDARD_MLP.has(mt)) mlp = 'standard';
  else if (!GATED_MLP.has(mt)) warnings.push(`Unknown family "${mt}": assumed gated MLP (3 matrices). Check the MLP type.`);

  const isGpt2 = mt === 'gpt2' || mt === 'gpt_bigcode';
  const isNeox = mt === 'gpt_neox';
  let ff = pick('intermediate_size', 'n_inner', 'ffn_dim') ?? 4 * d;

  // Biases.
  let qkv_bias = Boolean(c.attention_bias);
  let o_bias = Boolean(c.attention_bias);
  let mlp_bias = Boolean(c.mlp_bias);
  if (mt === 'qwen2' || mt === 'qwen2_moe') { qkv_bias = true; o_bias = false; }
  if (isGpt2 || isNeox) { qkv_bias = true; o_bias = true; mlp_bias = true; }

  // Norms.
  const norm = isGpt2 || isNeox || mt === 'opt' ? 'layernorm' : 'rmsnorm';
  const N_norm = /^gemma[23]/.test(mt) ? 4 : 2;
  let qk_norm = 'none';
  if (mt === 'qwen3' || mt === 'qwen3_moe' || mt === 'gemma3' || mt === 'gemma3_text') qk_norm = 'per_head';
  if (mt === 'olmo2') qk_norm = 'full';

  const pos = isGpt2 ? 'learned' : 'rope';

  // Sliding-window attention.
  let W = 0;
  let L_swa = 0;
  const sw = pick('sliding_window');
  if (sw && sw < P) {
    if (Array.isArray(c.layer_types)) {
      L_swa = c.layer_types.filter((t) => t === 'sliding_attention').length;
    } else if (c.sliding_window_pattern) {
      L_swa = L - Math.floor(L / c.sliding_window_pattern);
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
      const step = c.decoder_sparse_step ?? 1;
      const dense = new Set(c.mlp_only_layers ?? []);
      for (let i = 0; i < L; i++) if (!dense.has(i) && (i + 1) % step === 0) L_moe++;
    }
    if (c.shared_expert_intermediate_size) {
      S = 1;
      ff_s = c.shared_expert_intermediate_size;
      warnings.push('Shared-expert gate (d × 1 per layer) is not counted.');
    }
    if (c.router_bias || mt === 'gpt_oss') warnings.push('Router and expert biases are not counted.');
  }

  const arch = normalizeArch({
    name: name ?? c._name_or_path ?? mt ?? 'Imported',
    V, d, L, P, n_q, n_kv, d_h, qkv_bias, o_bias, qk_norm, W, L_swa,
    mlp, ff, mlp_bias, E, k, ff_e, S, ff_s, L_moe, norm, N_norm, pos, tie,
  });
  return { arch, warnings };
}

// Explain a known gap between our count and the Hub's safetensors count.
// Returns { note, unexplained }: `unexplained` is the difference left over, 0 if none.
export function explainHFCount(arch, hf, ours) {
  if (hf == null || hf === ours) return { note: null, unexplained: 0 };
  if (arch.tie && hf - ours === arch.V * arch.d) {
    return { note: 'safetensors stores the tied LM head as its own tensor: P_hf = P_total + V · d', unexplained: 0 };
  }
  if (hf - ours === arch.L * arch.P * arch.P) {
    return { note: 'safetensors also stores L causal-mask buffers of P × P values, which are not parameters', unexplained: 0 };
  }
  return { note: null, unexplained: hf - ours };
}
