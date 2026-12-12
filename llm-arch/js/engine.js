// Calculations. Every quantity is a formula string evaluated with `evaluate`,
// so the formula shown on the page is exactly what produced the number.
// Results are rows: { id, label, formula, subst, value, unit, note, approx }.
// Row ids depend only on the scenario, never on the model, so two models line up.

import { evaluate, substitute } from './expr.js';
import { effectiveArch } from './model.js';
import { t, tMaybe } from './i18n.js';

// A message: a dictionary key, [key, params], or an already translated value (msg, lit).
const tr = (x) => (x == null ? x : typeof x === 'string' ? t(x) : Array.isArray(x) ? t(...x) : String(x));
const lit = (s) => ({ toString: () => s });

export const DEFAULT_SCENARIO = {
  // Inference
  T: 8192, B: 1, w_bits: 16, kv_bits: 16,
  // Training
  method: 'full', prec: 'amp', opt: 'adamw', b: 1, s: 4096,
  ckpt: false, attn: 'flash', loss: 'standard',
  r: 16, lora_attn: true, lora_mlp: true, dq: true, ovh: 10,
};

export const PRECISIONS = {
  fp32: { label: 'FP32', b_w: 4, b_g: 4, b_m: 0, b_a: 4, b_st: 4,
    note: 'weights, gradients, optimizer states and activations in FP32' },
  amp: { label: 'BF16 autocast, FP32 weights', b_w: 4, b_g: 4, b_m: 0, b_a: 2, b_st: 4,
    note: 'FP32 weights and gradients, BF16 activations (HF Trainer with bf16=True)' },
  bf16_master: { label: 'BF16 + FP32 master copy', b_w: 2, b_g: 2, b_m: 4, b_a: 2, b_st: 4,
    note: 'BF16 working weights and gradients, FP32 master weights and optimizer states (DeepSpeed, Megatron)' },
  bf16_pure: { label: 'Pure BF16', b_w: 2, b_g: 2, b_m: 0, b_a: 2, b_st: 2,
    note: 'everything in BF16, no FP32 copy' },
};

export const OPTIMIZERS = {
  adamw: { label: 'AdamW', n_st: 2, note: 'two states per parameter: m and v' },
  adamw8: { label: 'AdamW 8-bit (bitsandbytes)', n_st: 2, b_st: 1, note: 'two 8-bit states; block-wise scales not counted' },
  lion: { label: 'Lion', n_st: 1, note: 'one state per parameter: momentum' },
  sgdm: { label: 'SGD with momentum', n_st: 1, note: 'one state per parameter: momentum' },
  sgd: { label: 'SGD', n_st: 0, note: 'no optimizer state' },
};

export const METHODS = {
  full: 'Full training / full fine-tuning',
  lora: 'LoRA (frozen BF16 base)',
  qlora: 'QLoRA (frozen 4-bit NF4 base)',
};

class Rows {
  constructor(vars) { this.vars = vars; this.list = []; }
  // Evaluate `formula`, store the result under `id` so later formulas can use it.
  // Labels, notes and texts are translated here; formulas and symbols never are.
  add(id, label, formula, unit, opts = {}) {
    const value = evaluate(formula, this.vars);
    const row = { id, label: t(label), formula, subst: substitute(formula, this.vars), value, unit, ...opts };
    if (row.note != null) row.note = tr(row.note);
    this.vars[id] = value;
    this.list.push(row);
    return value;
  }
  text(id, label, text, rule, opts = {}) {
    // Rules are mostly symbols; the few with words are in the dictionary.
    this.list.push({ id, label: t(label), text: tr(text), rule: tMaybe(rule), unit: 'text', ...opts });
  }
}

function archVars(a) {
  return {
    V: a.V, d: a.d, L: a.L, P: a.P, n_q: a.n_q, n_kv: a.n_kv, d_h: a.d_h, ff: a.ff,
    E: a.E, k: a.k, ff_e: a.ff_e, S: a.S, ff_s: a.ff_s, L_moe: a.L_moe, L_dense: a.L - a.L_moe,
    N_norm: a.N_norm, W: a.W, L_conv: a.L_conv, k_conv: a.k_conv, L_att: a.L - a.L_conv,
    L_swa: a.L_swa, L_full: a.L - a.L_conv - a.L_swa,
    q_lora: a.q_lora, kv_lora: a.kv_lora, d_nope: a.d_nope, d_rope: a.d_rope, d_v: a.d_v, n_mtp: a.n_mtp,
    L_norope: a.L_norope, q_scale: a.q_scale,
  };
}

// Display names of the MLP: the GLU variant follows the activation.
const GLU = { silu: 'SwiGLU', gelu: 'GeGLU', relu: 'ReGLU' };
const ACT = { silu: 'SiLU', gelu: 'GELU', relu: 'ReLU' };
export const mlpName = (a) => (a.mlp === 'gated' ? GLU[a.act] ?? 'GLU' : ACT[a.act] ?? 'MLP');

// Weight vectors of size d in one norm: a weight, and for LayerNorm usually a bias.
export const normVecs = (a) => (a.norm === 'layernorm' ? 2 : 1);
export const normName = (a) => (a.norm === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm');

// Where the norms of a layer sit, from their number: 1 = before attention, 2 = also before the MLP (or
// both after, with norm_pos = post), 3 = also after attention, 4 = also after the MLP.
export function normSlots(a) {
  if (a.N_norm === 2 && a.norm_pos === 'post') return { preAttn: false, postAttn: true, preMlp: false, postMlp: true };
  return { preAttn: a.N_norm >= 1, postAttn: a.N_norm >= 3, preMlp: a.N_norm >= 2, postMlp: a.N_norm >= 4 };
}

// MLA, as formula terms: the Q path (direct, or through a q_lora bottleneck), the KV latent, the output.
const mlaQ = (a) => (a.q_lora ? 'd · q_lora + q_lora + q_lora · n_q · (d_nope + d_rope)' : 'd · n_q · (d_nope + d_rope)');
const mlaQLin = (a) => (a.q_lora ? 'd · q_lora + q_lora · n_q · (d_nope + d_rope)' : 'd · n_q · (d_nope + d_rope)');

// Constant steps without parameters; CAP holds the two soft caps of Gemma 2 (cap · tanh(x / cap)).
export const CAP = { scores: 50, logits: 30 };
const SCALING = { none: 'none', emb: 'embedding × √d', caps: 'embedding × √d, soft caps on attention scores (50) and logits (30)', logits: 'logits × constant' };

// Number of matrices in one MLP: gated (gate, up, down) = 3, standard (up, down) = 2.
const nMat = (a) => (a.mlp === 'gated' ? 3 : 2);

function properties(a, vars) {
  const r = new Rows(vars);
  const mla = a.attn === 'mla';
  const type = mla ? 'MLA (multi-head latent)' : a.n_kv === a.n_q ? 'MHA (multi-head)' : a.n_kv === 1 ? 'MQA (multi-query)' : 'GQA (grouped-query)';
  r.text('attn_type', 'Attention type', type, mla ? 'attn = mla' : 'n_kv = n_q → MHA; n_kv = 1 → MQA; otherwise GQA');
  if (mla) r.text('q_per_kv', 'Query heads per KV head', '—', 'MLA: K and V per head, from one latent');
  else r.add('q_per_kv', 'Query heads per KV head', 'n_q / n_kv', 'ratio');
  r.add('attn_width', 'Attention width (Q heads × head dim)', mla ? 'n_q · (d_nope + d_rope)' : 'n_q · d_h', 'count');
  r.add('attn_width_ratio', 'Attention width / hidden size', mla ? 'n_q · (d_nope + d_rope) / d' : 'n_q · d_h / d', 'ratio');
  if (mla) r.text('kv_width', 'K (or V) width', '—', 'MLA');
  else r.add('kv_width', 'K (or V) width', 'n_kv · d_h', 'count');
  r.add('kv_w', 'KV cache values per token, one layer', mla ? 'kv_lora + d_rope' : '2 · n_kv · d_h', 'count',
    { note: mla ? 'the compressed latent and the shared RoPE key, as vLLM, SGLang and llama.cpp cache them; HF Transformers 4 keeps full K and V' : 'a key and a value per KV head' });
  r.add('L_att', 'Attention layers', 'L − L_conv', 'count');
  r.add('L_conv_p', 'Short-conv layers', 'L_conv', 'count');
  r.add('L_dense', 'Dense MLP layers', 'L − L_moe', 'count');
  r.add('mlp_ratio', 'Dense MLP expansion', 'ff / d', 'ratio',
    vars.L_dense === 0 ? { note: 'no dense MLP layers in this model' } : {});
  r.add('L_moe_p', 'MoE layers', 'L_moe', 'count');
  if (a.E > 0) {
    r.add('expert_ratio', 'Expert MLP expansion', 'ff_e / d', 'ratio');
    r.add('active_experts', 'Active experts per token', 'k / E · 100', 'percent', { note: ['{k} of {E} routed experts', a] });
  } else {
    r.text('expert_ratio', 'Expert MLP expansion', '—', 'E = 0');
    r.text('active_experts', 'Active experts per token', '—', 'E = 0');
  }
  r.add('L_full_p', 'Full-attention layers', 'L_att − L_swa', 'count');
  r.text('swa', 'Sliding window', a.L_swa ? ['{W} tokens in {L_swa} of {L} layers', a] : 'none', 'W, L_swa');
  r.text('mlp_type', 'MLP type', a.mlp === 'gated' ? ['{name}: gated, 3 matrices (gate, up, down)', { name: mlpName(a) }] : ['{name}: standard, 2 matrices (up, down)', { name: mlpName(a) }], 'mlp, act');
  r.text('norms', 'Norms', ['{n} per layer + 1 final, {norm}', { n: a.N_norm, norm: normName(a) }], 'N_norm');
  const at = normSlots(a);
  r.text('block_p', 'Attention and MLP', a.parallel ? 'in parallel, on the same input' : 'one after the other', 'parallel');
  const shared = a.parallel && a.N_norm === 1;
  const places = shared ? [t('before attention and the MLP, shared')] : [at.preAttn && t('before attention'), at.postAttn && t('after attention'), at.preMlp && t('before the MLP'), at.postMlp && t('after the MLP')].filter(Boolean);
  r.text('norm_pos_p', 'Norm position', places.length ? lit(places.join(', ')) : 'none', 'N_norm, norm_pos');
  r.text('qk_norm_p', 'QK-norm', { none: 'no', per_head: 'yes, per head', full: 'yes, full projection' }[a.qk_norm], 'qk_norm');
  const biases = [a.qkv_bias && 'Q/K/V', a.o_bias && t('output'), a.mlp_bias && 'MLP', a.head_bias && 'LM head'].filter(Boolean);
  r.text('biases', 'Linear biases', biases.length ? lit(biases.join(', ')) : 'none', 'qkv_bias, o_bias, mlp_bias, head_bias');
  r.text('pos_p', 'Positions', a.pos === 'rope' ? 'RoPE (no parameters)' : ['learned, {P} positions', a], 'pos');
  r.text('rope_dim_p', 'RoPE values per head', a.pos !== 'rope' ? '—' : lit(mla ? `${a.d_rope} / ${a.d_h}` : `${a.rope_dim || a.d_h} / ${a.d_h}`), mla ? 'd_rope' : 'rope_dim');
  r.add('L_norope_p', 'Attention layers without RoPE', 'L_norope', 'count');
  r.text('scale_p', 'Attention scores divided by', mla ? lit('√(d_nope + d_rope)') : lit(a.q_scale ? `√${a.q_scale}` : '√d_h'), 'q_scale');
  r.text('scaling_p', 'Constant scaling', SCALING[a.scaling], 'scaling');
  r.text('tie_p', 'Embedding and LM head', a.tie ? 'tied (one shared matrix)' : 'separate matrices', 'tie');
  r.add('mtp_p', 'Multi-token prediction (MTP) modules', 'n_mtp', 'count');
  return r.list;
}

function parameters(a, vars, meta) {
  const r = new Rows(vars);
  const m = nMat(a);
  r.add('P_emb', 'Token embedding', 'V · d', 'params');
  r.add('P_pos', 'Position embedding', a.pos === 'learned' ? 'P · d' : '0', 'params',
    a.pos === 'learned' ? {} : { note: 'RoPE has no parameters' });

  let attn;
  let attnNote;
  if (a.attn === 'mla') {
    attn = [mlaQ(a), 'd · (kv_lora + d_rope) + kv_lora', 'kv_lora · n_q · (d_nope + d_v)', 'n_q · d_v · d'];
    attnNote = [a.q_lora ? 'Q: down to q_lora, norm, up to the heads' : 'Q projection', 'KV latent and shared RoPE key, with its norm', 'K and V of every head from the latent', 'output projection'];
  } else {
    attn = ['d · n_q · d_h', '2 · d · n_kv · d_h', 'n_q · d_h · d'];
    attnNote = ['Q projection', 'K and V projections', 'output projection'];
    if (a.qkv_bias) { attn.push('n_q · d_h + 2 · n_kv · d_h'); attnNote.push('Q/K/V biases'); }
    if (a.qk_norm === 'per_head') { attn.push('2 · d_h'); attnNote.push('QK-norm weights (one per head dim, shared by heads)'); }
    if (a.qk_norm === 'full') { attn.push('n_q · d_h + n_kv · d_h'); attnNote.push('QK-norm weights over full projections'); }
  }
  if (a.o_bias) { attn.push('d'); attnNote.push('output bias'); }
  r.add('P_attn', 'Attention, one layer', attn.join(' + '), 'params', { note: ['terms: {list}', { list: attnNote.map((x) => t(x)).join('; ') }] });
  r.add('P_conv', 'Short conv, one layer', a.L_conv > 0 ? '4 · d · d + d · k_conv' : '0', 'params',
    { note: a.L_conv > 0 ? 'in_proj (d → 3d), depthwise conv (k_conv per channel), out_proj (d → d)' : 'no short-conv layers' });

  let mlp = `${m} · d · ff`;
  if (a.mlp_bias) mlp += a.mlp === 'gated' ? ' + 2 · ff + d' : ' + ff + d';
  r.add('P_mlp', 'Dense MLP, one layer', mlp, 'params',
    { note: a.mlp === 'gated' ? (a.mlp_bias ? 'gate, up and down matrices with biases' : 'gate, up and down matrices') : (a.mlp_bias ? 'up and down matrices with biases' : 'up and down matrices') });

  if (a.E > 0) {
    let moe = `E · ${m} · d · ff_e + d · E`;
    if (a.router_bias) moe += ' + E';
    if (a.S > 0) moe += ` + S · ${m} · d · ff_s`;
    r.add('P_moe', 'MoE MLP, one layer', moe, 'params',
      { note: lit([t('E experts + router (d · E)'), a.router_bias && t('router bias (E)'), a.S && t('shared experts')].filter(Boolean).join(' + ')) });
  } else {
    r.add('P_moe', 'MoE MLP, one layer', '0', 'params', { note: 'dense model' });
  }
  r.add('P_norm', 'Norms, one layer', normVecs(a) === 1 ? 'N_norm · d' : 'N_norm · 2 · d', 'params',
    { note: { rmsnorm: 'RMSNorm has a weight vector', layernorm: 'LayerNorm has a weight and a bias vector', layernorm_w: 'LayerNorm without bias has a weight vector' }[a.norm] });

  r.add('P_attn_all', 'Attention, all layers', 'L_att · P_attn', 'params');
  r.add('P_conv_all', 'Short conv, all layers', 'L_conv · P_conv', 'params');
  r.add('P_mlp_all', 'Dense MLP, all layers', 'L_dense · P_mlp', 'params');
  r.add('P_moe_all', 'MoE MLP, all layers', 'L_moe · P_moe', 'params');
  r.add('P_norm_all', 'Norms, all layers + final', normVecs(a) === 1 ? 'L · P_norm + d' : 'L · P_norm + 2 · d', 'params');
  r.add('P_head', 'LM head', [!a.tie && 'V · d', a.head_bias && 'V'].filter(Boolean).join(' + ') || '0', 'params',
    a.tie ? { note: 'tied: reuses the token embedding matrix' } : a.head_bias ? { note: 'matrix and bias' } : {});
  if (a.n_mtp > 0) {
    r.add('P_mtp', 'MTP modules', `n_mtp · (P_attn + ${a.L_moe > 0 ? 'P_moe' : 'P_mlp'} + P_norm + 2 · d · d + ${normVecs(a) === 1 ? '3 · d' : '6 · d'} + 2 · V · d)`, 'params',
      { note: 'each: one block, a 2d → d projection, three norms, and its own copies of the embedding and LM head' });
  } else {
    r.add('P_mtp', 'MTP modules', '0', 'params', { note: 'no multi-token prediction modules' });
  }
  r.add('P_total', 'Total parameters', 'P_emb + P_pos + P_attn_all + P_conv_all + P_mlp_all + P_moe_all + P_norm_all + P_head + P_mtp', 'params', { strong: true });
  r.add('P_nonemb', 'Non-embedding parameters', 'P_total − P_emb − P_pos − P_head', 'params');
  r.add('emb_share', 'Embedding + LM head share', '(P_emb + P_head) / P_total · 100', 'percent');
  if (a.E > 0) {
    r.add('P_active', 'Active parameters per token', `P_total${a.n_mtp ? ' − P_mtp' : ''} − L_moe · (E − k) · ${m} · d · ff_e`, 'params',
      { strong: true, note: a.n_mtp ? 'all experts minus the ones not routed to, without the MTP modules' : 'all experts minus the ones not routed to' });
  } else {
    r.add('P_active', 'Active parameters per token', a.n_mtp ? 'P_total − P_mtp' : 'P_total', 'params',
      { note: a.n_mtp ? 'dense: every parameter is active, without the MTP modules' : 'dense: every parameter is active' });
  }
  r.add('active_share', 'Active share', 'P_active / P_total · 100', 'percent');
  if (meta?.hf_params) {
    vars.P_hf = meta.hf_params;
    const gguf = meta.count_src === 'gguf';
    // Neutral labels: A and B can take their reference from different sources; the note names it.
    const src = gguf ? 'GGUF tensor list' : 'Hugging Face safetensors metadata';
    r.add('P_hf', 'Reference parameter count', 'P_hf', 'params', { note: lit(`${t(src)}${meta.hf_note ? `; ${tMaybe(String(meta.hf_note))}` : ''}`) });
    if (meta.modified) r.text('hf_diff', 'Difference vs reference', '—', 'P_hf counts the model as loaded; fields were changed since');
    else r.add('hf_diff', 'Difference vs reference', '(P_total − P_hf) / P_hf · 100', 'percent');
  }
  return r.list;
}

function inference(a, sc, vars) {
  Object.assign(vars, { T: sc.T, B: sc.B, w_bits: sc.w_bits, kv_bits: sc.kv_bits });
  const r = new Rows(vars);
  if (a.n_mtp > 0) {
    r.add('M_w_inf', 'Weights', '(P_total − P_mtp) · w_bits / 8', 'bytes',
      { note: 'all experts resident; MTP modules not loaded (llama.cpp drops them, vLLM loads them only for speculative decoding); quantization scales not counted' });
  } else {
    r.add('M_w_inf', 'Weights', 'P_total · w_bits / 8', 'bytes', { note: 'all experts resident; quantization scales not counted' });
  }
  r.add('kv_tok', 'KV cache per token (all layers)', 'L_att · kv_w · kv_bits / 8', 'bytes',
    { note: a.L_conv ? 'attention layers only; short-conv layers keep a fixed state instead' : 'every layer is an attention layer' });
  if (a.L_swa > 0) {
    r.add('M_kv', 'KV cache', 'kv_w · kv_bits / 8 · B · (L_full · T + L_swa · min(T, W))', 'bytes',
      { note: 'sliding-window layers keep at most W tokens' });
  } else {
    r.add('M_kv', 'KV cache', 'kv_tok · T · B', 'bytes');
  }
  r.add('M_state', 'Short-conv state', a.L_conv > 0 ? 'L_conv · d · k_conv · kv_bits / 8 · B' : '0', 'bytes',
    { note: a.L_conv > 0 ? 'the last k_conv inputs per channel, per sequence: does not grow with T' : 'no short-conv layers' });
  r.add('M_inf', 'Weights + KV cache', 'M_w_inf + M_kv + M_state', 'bytes',
    { strong: true, note: 'activations, runtime buffers and framework overhead not included' });
  return r.list;
}

function training(a, sc, vars) {
  const m = nMat(a);
  const opt = OPTIMIZERS[sc.opt];
  const full = sc.method === 'full';
  const prec = PRECISIONS[sc.prec];
  // LoRA adapters are kept in FP32 (PEFT default); the frozen base computes in BF16.
  const b_a = full ? prec.b_a : 2;
  const b_st = opt.b_st ?? (full ? prec.b_st : 4);
  Object.assign(vars, {
    b: sc.b, s: sc.s, r: sc.r, ovh: sc.ovh, n_st: opt.n_st, b_st, b_a,
    b_w: full ? prec.b_w : 2, b_g: full ? prec.b_g : 0, b_m: full ? prec.b_m : 0,
  });
  const rows = new Rows(vars);

  // MTP modules are not loaded for fine-tuning (HF Transformers skips them), as in inference.
  const base = a.n_mtp > 0 ? '(P_total − P_mtp)' : 'P_total';
  if (full) {
    rows.add('P_train', 'Trainable parameters', a.n_mtp > 0 ? 'P_total − P_mtp' : 'P_total', 'params',
      a.n_mtp > 0 ? { note: 'without the MTP modules, which HF Transformers does not load' } : {});
    rows.add('M_w', 'Weights', `${base} · b_w`, 'bytes', { note: prec.note });
    rows.add('M_master', 'FP32 master weights', `${base} · b_m`, 'bytes',
      { note: prec.b_m ? 'FP32 copy updated by the optimizer' : 'no separate master copy in this mode' });
    rows.add('M_g', 'Gradients', `${base} · b_g`, 'bytes');
    rows.add('M_opt', 'Optimizer states', `${base} · n_st · b_st`, 'bytes', { note: lit(`${t(opt.label)}: ${t(opt.note)}`) });
    rows.add('M_adapter', 'Adapter (weights + grads + states)', '0', 'bytes', { note: 'no adapter in full training' });
  } else {
    const terms = [];
    if (sc.lora_attn) {
      if (a.attn === 'mla') terms.push(`L_att · r · (${a.q_lora ? '(d + q_lora) + (q_lora + n_q · (d_nope + d_rope))' : '(d + n_q · (d_nope + d_rope))'} + (d + kv_lora + d_rope) + (kv_lora + n_q · (d_nope + d_v)) + (n_q · d_v + d))`);
      else terms.push('L_att · r · (4 · d + 2 · n_q · d_h + 2 · n_kv · d_h)');
      if (a.L_conv > 0) terms.push('L_conv · r · 6 · d');
    }
    if (sc.lora_mlp) {
      terms.push(`L_dense · r · ${m} · (d + ff)`);
      if (a.E > 0) terms.push(`L_moe · r · (E · ${m} · (d + ff_e)${a.S ? ` + S · ${m} · (d + ff_s)` : ''})`);
    }
    rows.add('P_train', 'Trainable parameters (LoRA)', terms.length ? terms.join(' + ') : '0', 'params', {
      note: ['rank r on {what}; each matrix d_in × d_out gets r · (d_in + d_out)', {
        what: sc.lora_attn && sc.lora_mlp ? t('attention (and short-conv) projections and all MLP / expert matrices') : sc.lora_attn ? t('attention (and short-conv) projections') : sc.lora_mlp ? t('all MLP / expert matrices') : t('no matrices'),
      }],
    });
    if (sc.method === 'qlora') {
      vars.q_c = sc.dq ? 0.127 : 0.5;
      let lin = a.attn === 'mla'
        ? `L_att · (${mlaQLin(a)} + d · (kv_lora + d_rope) + kv_lora · n_q · (d_nope + d_v) + n_q · d_v · d) + L_dense · ${m} · d · ff`
        : `L_att · (2 · d · n_q · d_h + 2 · d · n_kv · d_h) + L_dense · ${m} · d · ff`;
      if (a.L_conv > 0) lin += ' + L_conv · 4 · d · d';
      if (a.E > 0) lin += ` + L_moe · (E · ${m} · d · ff_e + d · E${a.S ? ` + S · ${m} · d · ff_s` : ''})`;
      rows.add('P_lin', 'Quantized linear weights', lin, 'params', { note: 'linear layers inside the blocks; embedding, LM head and norms stay BF16' });
      rows.add('M_w', 'Frozen base weights', `P_lin · (4 + q_c) / 8 + (${a.n_mtp > 0 ? 'P_total − P_mtp' : 'P_total'} − P_lin) · 2`, 'bytes', {
        note: [a.n_mtp > 0 ? 'NF4 = 4 bits + q_c bits of block constants ({dq}), the rest BF16; MTP modules not loaded' : 'NF4 = 4 bits + q_c bits of block constants ({dq}), the rest BF16', { dq: t(sc.dq ? 'double quantization: 0.127' : 'no double quantization: 0.5') }],
      });
    } else {
      rows.add('M_w', 'Frozen base weights', `${base} · 2`, 'bytes', { note: a.n_mtp > 0 ? 'BF16, no gradients; MTP modules not loaded' : 'BF16, no gradients' });
    }
    rows.add('M_master', 'FP32 master weights', '0', 'bytes', { note: 'base is frozen' });
    rows.add('M_g', 'Gradients (base)', '0', 'bytes', { note: 'base is frozen' });
    rows.add('M_opt', 'Optimizer states (base)', '0', 'bytes', { note: 'base is frozen' });
    rows.add('M_adapter', 'Adapter (weights + grads + states)', 'P_train · (4 + 4 + n_st · b_st)', 'bytes',
      { note: ['FP32 adapter weights and gradients, {opt} states', { opt: t(opt.label) }] });
  }

  // Activations kept for the backward pass, per micro-batch. After Korthikanti et al. (2022),
  // without dropout, adapted to GQA, gated MLP and MoE.
  const ap = { approx: true };
  let attn = a.attn === 'mla'
    ? `b_a · s · b · (2 · d + ${a.q_lora ? 'q_lora + ' : ''}kv_lora + d_rope + n_q · (2 · (d_nope + d_rope) + 2 · d_v))`
    : 'b_a · s · b · (2 · d + (2 · n_q + 2 · n_kv) · d_h)';
  attn += sc.attn === 'flash' ? ' + 4 · b · n_q · s' : ' + b_a · b · n_q · s · s';
  const kern = t(sc.attn === 'flash' ? 'FlashAttention keeps only the FP32 log-sum-exp per head' : 'eager attention keeps the s × s softmax per head');
  rows.add('A_attn', 'Activations: attention, one layer', attn, 'bytes', {
    ...ap,
    note: a.attn === 'mla'
      ? ['norm input and output (2d), the latents, Q and K and V of every head, attention output; {kern}', { kern }]
      : ['norm input and output (2d), Q, K, V and attention output; {kern}', { kern }],
  });
  rows.add('A_conv', 'Activations: short conv, one layer', a.L_conv > 0 ? 'b_a · s · b · 8 · d' : '0', 'bytes', a.L_conv > 0
    ? { ...ap, note: 'norm input and output (2d), in_proj output (3d), gated input, conv output and gated output (3d)' }
    : { note: 'no short-conv layers' });
  rows.add('A_mlp', 'Activations: dense MLP, one layer',
    a.mlp === 'gated' ? 'b_a · s · b · (2 · d + 4 · ff)' : 'b_a · s · b · (2 · d + 2 · ff)', 'bytes', {
      ...ap, note: a.mlp === 'gated' ? 'norm input and output, gate, up, activation and product' : 'norm input and output, up and activation',
    });
  if (a.E > 0) {
    const per = a.mlp === 'gated' ? '4 · ff_e' : '2 · ff_e';
    const sh = a.S ? ` + S · ${a.mlp === 'gated' ? 4 : 2} · ff_s` : '';
    rows.add('A_moe', 'Activations: MoE MLP, one layer', `b_a · s · b · (2 · d + k · (d + ${per})${sh}) + 4 · s · b · E`, 'bytes', {
      ...ap, note: 'each token is copied to k experts; FP32 router probabilities',
    });
  } else {
    rows.add('A_moe', 'Activations: MoE MLP, one layer', '0', 'bytes', { note: 'dense model' });
  }
  if (sc.ckpt) {
    const mlpMax = a.L_moe === 0 ? 'A_mlp' : a.L_moe === a.L ? 'A_moe' : 'max(A_mlp, A_moe)';
    const mixMax = a.L_conv === 0 ? 'A_attn' : a.L_conv === a.L ? 'A_conv' : 'max(A_attn, A_conv)';
    rows.add('A_layers', 'Activations: all layers', `L · b_a · s · b · d + ${mixMax} + ${mlpMax}`, 'bytes', {
      ...ap, note: 'gradient checkpointing: each layer input is kept, one layer is recomputed at a time',
    });
  } else {
    rows.add('A_layers', 'Activations: all layers', 'L_att · A_attn + L_conv · A_conv + L_dense · A_mlp + L_moe · A_moe', 'bytes', ap);
  }
  if (sc.loss === 'fused') {
    rows.add('A_logits', 'Logits and loss', '0', 'bytes', { ...ap, note: 'fused / chunked cross-entropy never materializes full logits (approximation)' });
  } else if (b_a === 4) {
    rows.add('A_logits', 'Logits and loss', 's · b · V · (4 + 4)', 'bytes', { ...ap, note: 'FP32 logits and their gradient' });
  } else {
    rows.add('A_logits', 'Logits and loss', 's · b · V · (2 + 4 + 4)', 'bytes', {
      ...ap, note: 'BF16 logits, FP32 copy for the loss, FP32 gradient',
    });
  }
  rows.add('M_sum', 'Subtotal', 'M_w + M_master + M_g + M_opt + M_adapter + A_layers + A_logits', 'bytes');
  rows.add('M_ovh', 'Framework overhead', 'M_sum · ovh / 100', 'bytes', { ...ap, note: 'CUDA context, allocator fragmentation, temporary buffers' });
  rows.add('M_train', 'Training memory, one GPU', 'M_sum + M_ovh', 'bytes', { strong: true, ...ap, note: 'no sharding (ZeRO / FSDP) and no offloading' });
  return rows.list;
}

const byId = (rows) => Object.fromEntries(rows.filter((x) => x.unit !== 'text').map((x) => [x.id, x.value]));

// `arch` holds the values as typed; the formulas use the effective architecture,
// and `notes` say which limits changed what.
export function compute(arch, sc, meta) {
  const { arch: a, notes } = effectiveArch(arch);
  arch = a;
  const vars = archVars(arch);
  const props = properties(arch, vars);
  const params = parameters(arch, vars, meta);
  const inf = inference(arch, sc, vars);
  const train = training(arch, sc, vars);
  const v = { ...byId(params), ...byId(inf), ...byId(train) };
  return {
    arch, notes, props, params, inf, train,
    bars: {
      params: [
        ['emb', t('Embedding'), v.P_emb], ['pos', t('Positions'), v.P_pos], ['attn', t('Attention'), v.P_attn_all],
        ['conv', t('Short conv'), v.P_conv_all], ['mlp', t('Dense MLP'), v.P_mlp_all], ['moe', t('MoE experts'), v.P_moe_all],
        ['norm', t('Norms'), v.P_norm_all], ['head', 'LM head', v.P_head], ['mtp', 'MTP', v.P_mtp],
      ],
      inf: [['w', t('Weights'), v.M_w_inf], ['kv', 'KV cache', v.M_kv], ['state', t('Short-conv state'), v.M_state]],
      train: [
        ['w', t('Weights'), v.M_w], ['master', t('Master weights'), v.M_master], ['g', t('Gradients'), v.M_g],
        ['opt', t('Optimizer'), v.M_opt], ['adapter', t('Adapter'), v.M_adapter], ['act', t('Activations'), v.A_layers],
        ['logits', t('Logits'), v.A_logits], ['ovh', t('Overhead'), v.M_ovh],
      ],
    },
    totals: { params: v.P_total, inf: v.M_inf, train: v.M_train },
  };
}

// Short architecture labels per field group, in standard abbreviations, from the architecture the
// formulas use: { text, help }, the help saying what the abbreviation means. A card shows them in each
// group legend and, joined, under the model name.
const GLU_HELP = { silu: 'gated MLP with SiLU, 3 matrices', gelu: 'gated MLP with GELU, 3 matrices', relu: 'gated MLP with ReLU, 3 matrices' };
export function archTags(arch) {
  const { arch: a } = effectiveArch(arch);
  const tag = (text, help, params) => ({ text, help: t(help, params) });
  const L_att = a.L - a.L_conv;
  const attn = [];
  if (L_att > 0) {
    if (a.attn === 'mla') attn.push(tag('MLA', 'multi-head latent attention: K and V of every head come from one compressed latent, which is cached instead of K and V'));
    else if (a.n_kv === a.n_q) attn.push(tag('MHA', 'multi-head attention: every query head has its own K and V head'));
    else if (a.n_kv === 1) attn.push(tag('MQA', 'multi-query attention: all query heads share one K and V head'));
    else attn.push(tag(a.n_q % a.n_kv ? 'GQA' : `GQA ${a.n_q / a.n_kv}:1`, 'grouped-query attention: {n} query heads share one K and V head', { n: a.n_q % a.n_kv ? `${a.n_q}/${a.n_kv}` : a.n_q / a.n_kv }));
    if (a.qk_norm !== 'none') attn.push(tag('QK-norm', 'a norm on queries and keys before their dot product'));
    if (a.L_norope > 0) attn.push(tag(`NoPE ×${a.L_norope}`, 'attention layers that skip RoPE: {n} of {L}', { n: a.L_norope, L: a.L }));
    if (a.scaling === 'caps') attn.push(tag('soft cap', 'attention scores and logits pass through cap · tanh(x / cap)'));
    if (a.qkv_bias) attn.push(tag('QKV bias', 'biases on the Q, K and V projections'));
    if (a.L_swa > 0) attn.push(tag(`SWA ${a.W} ×${a.L_swa}`, 'sliding-window attention: {n} layers attend only to the last {W} tokens', { n: a.L_swa, W: a.W }));
  }
  if (a.L_conv > 0) attn.push(tag(`conv ${a.L_conv}/${a.L}`, 'short convolutions instead of attention in {n} of {L} layers', { n: a.L_conv, L: a.L }));
  const mlp = [a.mlp === 'gated' ? tag(mlpName(a), GLU_HELP[a.act] ?? 'gated MLP, 3 matrices') : tag(mlpName(a), 'standard MLP with {act}, 2 matrices', { act: mlpName(a) })];
  if (a.E > 0 && a.L_moe > 0) {
    mlp.push(tag(`MoE ${a.E} top-${a.k}`, 'mixture of experts: {E} experts, {k} active per token', a));
    if (a.S > 0) mlp.push(tag(`+${a.S} shared`, 'shared experts, active for every token: {S}', a));
    if (a.L_moe < a.L) mlp.push(tag(`MoE ${a.L_moe}/${a.L}`, 'MoE in {n} of {L} layers, a dense MLP in the rest', { n: a.L_moe, L: a.L }));
  }
  const block = [a.norm === 'rmsnorm' ? tag('RMSNorm', 'RMSNorm: a weight per channel, no bias') : a.norm === 'layernorm' ? tag('LayerNorm', 'LayerNorm: a weight and a bias per channel') : tag('LayerNorm', 'LayerNorm without bias: a weight per channel')];
  if (a.parallel) block.push(tag('parallel', 'attention and the MLP read the same input, and both outputs are added to the stream'));
  if (a.N_norm === 2 && a.norm_pos === 'post') block.push(tag('post-norm', 'norms after attention and after the MLP, before each is added to the stream'));
  if (a.N_norm === 4) block.push(tag('sandwich norm', 'norms before and after both attention and the MLP, 4 per layer'));
  const emb = [a.pos === 'rope' ? tag('RoPE', 'rotary position embedding: positions rotate Q and K, no parameters') : tag('learned pos.', 'learned position embedding: a P × d table')];
  emb.push(a.tie ? tag('tied embeddings', 'the LM head reuses the token embedding matrix') : tag('untied embeddings', 'the LM head has its own V × d matrix, separate from the token embedding'));
  if (a.n_mtp > 0) emb.push(tag(`MTP ×${a.n_mtp}`, 'multi-token prediction modules: predict tokens further ahead, for training and speculative decoding'));
  return { 'Embedding and LM head': emb, 'Block × L': block, Attention: attn, 'MLP / MoE': mlp };
}
