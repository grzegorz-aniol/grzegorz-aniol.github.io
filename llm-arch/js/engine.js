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
    N_norm: a.N_norm, W: a.W, L_swa: a.L_swa, L_full: a.L - a.L_swa,
  };
}

// Number of matrices in one MLP: gated (gate, up, down) = 3, standard (up, down) = 2.
const nMat = (a) => (a.mlp === 'gated' ? 3 : 2);

function properties(a, vars) {
  const r = new Rows(vars);
  const type = a.n_kv === a.n_q ? 'MHA (multi-head)' : a.n_kv === 1 ? 'MQA (multi-query)' : 'GQA (grouped-query)';
  r.text('attn_type', 'Attention type', type, 'n_kv = n_q → MHA; n_kv = 1 → MQA; otherwise GQA');
  r.add('q_per_kv', 'Query heads per KV head', 'n_q / n_kv', 'ratio');
  r.add('attn_width', 'Attention width (Q heads × head dim)', 'n_q · d_h', 'count');
  r.add('attn_width_ratio', 'Attention width / hidden size', 'n_q · d_h / d', 'ratio');
  r.add('kv_width', 'K (or V) width', 'n_kv · d_h', 'count');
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
  r.add('L_full_p', 'Full-attention layers', 'L − L_swa', 'count');
  r.text('swa', 'Sliding window', a.L_swa ? ['{W} tokens in {L_swa} of {L} layers', a] : 'none', 'W, L_swa');
  r.text('mlp_type', 'MLP type', a.mlp === 'gated' ? 'gated, 3 matrices (gate, up, down)' : 'standard, 2 matrices (up, down)', 'mlp');
  r.text('norms', 'Norms', ['{n} per layer + 1 final, {norm}', { n: a.N_norm, norm: a.norm === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm' }], 'N_norm');
  r.text('qk_norm_p', 'QK-norm', { none: 'no', per_head: 'yes, per head', full: 'yes, full projection' }[a.qk_norm], 'qk_norm');
  const biases = [a.qkv_bias && 'Q/K/V', a.o_bias && t('output'), a.mlp_bias && 'MLP'].filter(Boolean);
  r.text('biases', 'Linear biases', biases.length ? lit(biases.join(', ')) : 'none', 'qkv_bias, o_bias, mlp_bias');
  r.text('pos_p', 'Positions', a.pos === 'rope' ? 'RoPE (no parameters)' : ['learned, {P} positions', a], 'pos');
  r.text('tie_p', 'Embedding and LM head', a.tie ? 'tied (one shared matrix)' : 'separate matrices', 'tie');
  return r.list;
}

function parameters(a, vars, meta) {
  const r = new Rows(vars);
  const m = nMat(a);
  r.add('P_emb', 'Token embedding', 'V · d', 'params');
  r.add('P_pos', 'Position embedding', a.pos === 'learned' ? 'P · d' : '0', 'params',
    a.pos === 'learned' ? {} : { note: 'RoPE has no parameters' });

  const attn = ['d · n_q · d_h', '2 · d · n_kv · d_h', 'n_q · d_h · d'];
  const attnNote = ['Q projection', 'K and V projections', 'output projection'];
  if (a.qkv_bias) { attn.push('n_q · d_h + 2 · n_kv · d_h'); attnNote.push('Q/K/V biases'); }
  if (a.o_bias) { attn.push('d'); attnNote.push('output bias'); }
  if (a.qk_norm === 'per_head') { attn.push('2 · d_h'); attnNote.push('QK-norm weights (one per head dim, shared by heads)'); }
  if (a.qk_norm === 'full') { attn.push('n_q · d_h + n_kv · d_h'); attnNote.push('QK-norm weights over full projections'); }
  r.add('P_attn', 'Attention, one layer', attn.join(' + '), 'params', { note: ['terms: {list}', { list: attnNote.map((x) => t(x)).join('; ') }] });

  let mlp = `${m} · d · ff`;
  if (a.mlp_bias) mlp += a.mlp === 'gated' ? ' + 2 · ff + d' : ' + ff + d';
  r.add('P_mlp', 'Dense MLP, one layer', mlp, 'params',
    { note: a.mlp === 'gated' ? (a.mlp_bias ? 'gate, up and down matrices with biases' : 'gate, up and down matrices') : (a.mlp_bias ? 'up and down matrices with biases' : 'up and down matrices') });

  if (a.E > 0) {
    let moe = `E · ${m} · d · ff_e + d · E`;
    if (a.S > 0) moe += ` + S · ${m} · d · ff_s`;
    r.add('P_moe', 'MoE MLP, one layer', moe, 'params',
      { note: a.S ? 'E experts + router (d · E) + shared experts' : 'E experts + router (d · E)' });
  } else {
    r.add('P_moe', 'MoE MLP, one layer', '0', 'params', { note: 'dense model' });
  }
  r.add('P_norm', 'Norms, one layer', a.norm === 'rmsnorm' ? 'N_norm · d' : 'N_norm · 2 · d', 'params',
    { note: a.norm === 'rmsnorm' ? 'RMSNorm has a weight vector' : 'LayerNorm has a weight and a bias vector' });

  r.add('P_attn_all', 'Attention, all layers', 'L · P_attn', 'params');
  r.add('P_mlp_all', 'Dense MLP, all layers', 'L_dense · P_mlp', 'params');
  r.add('P_moe_all', 'MoE MLP, all layers', 'L_moe · P_moe', 'params');
  r.add('P_norm_all', 'Norms, all layers + final', a.norm === 'rmsnorm' ? 'L · P_norm + d' : 'L · P_norm + 2 · d', 'params');
  r.add('P_head', 'LM head', a.tie ? '0' : 'V · d', 'params',
    a.tie ? { note: 'tied: reuses the token embedding matrix' } : {});
  r.add('P_total', 'Total parameters', 'P_emb + P_pos + P_attn_all + P_mlp_all + P_moe_all + P_norm_all + P_head', 'params', { strong: true });
  r.add('P_nonemb', 'Non-embedding parameters', 'P_total − P_emb − P_pos − P_head', 'params');
  r.add('emb_share', 'Embedding + LM head share', '(P_emb + P_head) / P_total · 100', 'percent');
  if (a.E > 0) {
    r.add('P_active', 'Active parameters per token', `P_total − L_moe · (E − k) · ${m} · d · ff_e`, 'params',
      { strong: true, note: 'all experts minus the ones not routed to' });
  } else {
    r.add('P_active', 'Active parameters per token', 'P_total', 'params', { note: 'dense: every parameter is active' });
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
  r.add('M_w_inf', 'Weights', 'P_total · w_bits / 8', 'bytes', { note: 'all experts resident; quantization scales not counted' });
  r.add('kv_tok', 'KV cache per token (all layers)', '2 · L · n_kv · d_h · kv_bits / 8', 'bytes',
    { note: 'a key and a value per KV head per layer' });
  if (a.L_swa > 0) {
    r.add('M_kv', 'KV cache', '2 · n_kv · d_h · kv_bits / 8 · B · (L_full · T + L_swa · min(T, W))', 'bytes',
      { note: 'sliding-window layers keep at most W tokens' });
  } else {
    r.add('M_kv', 'KV cache', 'kv_tok · T · B', 'bytes');
  }
  r.add('M_inf', 'Weights + KV cache', 'M_w_inf + M_kv', 'bytes',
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

  if (full) {
    rows.add('P_train', 'Trainable parameters', 'P_total', 'params');
    rows.add('M_w', 'Weights', 'P_total · b_w', 'bytes', { note: prec.note });
    rows.add('M_master', 'FP32 master weights', 'P_total · b_m', 'bytes',
      { note: prec.b_m ? 'FP32 copy updated by the optimizer' : 'no separate master copy in this mode' });
    rows.add('M_g', 'Gradients', 'P_total · b_g', 'bytes');
    rows.add('M_opt', 'Optimizer states', 'P_total · n_st · b_st', 'bytes', { note: lit(`${t(opt.label)}: ${t(opt.note)}`) });
    rows.add('M_adapter', 'Adapter (weights + grads + states)', '0', 'bytes', { note: 'no adapter in full training' });
  } else {
    const terms = [];
    if (sc.lora_attn) terms.push('L · r · (4 · d + 2 · n_q · d_h + 2 · n_kv · d_h)');
    if (sc.lora_mlp) {
      terms.push(`L_dense · r · ${m} · (d + ff)`);
      if (a.E > 0) terms.push(`L_moe · r · (E · ${m} · (d + ff_e)${a.S ? ` + S · ${m} · (d + ff_s)` : ''})`);
    }
    rows.add('P_train', 'Trainable parameters (LoRA)', terms.length ? terms.join(' + ') : '0', 'params', {
      note: ['rank r on {what}; each matrix d_in × d_out gets r · (d_in + d_out)', {
        what: sc.lora_attn && sc.lora_mlp ? t('Q, K, V, O and all MLP / expert matrices') : sc.lora_attn ? 'Q, K, V, O' : sc.lora_mlp ? t('all MLP / expert matrices') : t('no matrices'),
      }],
    });
    if (sc.method === 'qlora') {
      vars.q_c = sc.dq ? 0.127 : 0.5;
      let lin = `L · (2 · d · n_q · d_h + 2 · d · n_kv · d_h) + L_dense · ${m} · d · ff`;
      if (a.E > 0) lin += ` + L_moe · (E · ${m} · d · ff_e + d · E${a.S ? ` + S · ${m} · d · ff_s` : ''})`;
      rows.add('P_lin', 'Quantized linear weights', lin, 'params', { note: 'linear layers inside the blocks; embedding, LM head and norms stay BF16' });
      rows.add('M_w', 'Frozen base weights', 'P_lin · (4 + q_c) / 8 + (P_total − P_lin) · 2', 'bytes', {
        note: ['NF4 = 4 bits + q_c bits of block constants ({dq}), the rest BF16', { dq: t(sc.dq ? 'double quantization: 0.127' : 'no double quantization: 0.5') }],
      });
    } else {
      rows.add('M_w', 'Frozen base weights', 'P_total · 2', 'bytes', { note: 'BF16, no gradients' });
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
  let attn = 'b_a · s · b · (2 · d + (2 · n_q + 2 · n_kv) · d_h)';
  attn += sc.attn === 'flash' ? ' + 4 · b · n_q · s' : ' + b_a · b · n_q · s · s';
  rows.add('A_attn', 'Activations: attention, one layer', attn, 'bytes', {
    ...ap,
    note: ['norm input and output (2d), Q, K, V and attention output; {kern}', { kern: t(sc.attn === 'flash' ? 'FlashAttention keeps only the FP32 log-sum-exp per head' : 'eager attention keeps the s × s softmax per head') }],
  });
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
    rows.add('A_layers', 'Activations: all layers', `L · b_a · s · b · d + A_attn + ${mlpMax}`, 'bytes', {
      ...ap, note: 'gradient checkpointing: each layer input is kept, one layer is recomputed at a time',
    });
  } else {
    rows.add('A_layers', 'Activations: all layers', 'L · A_attn + L_dense · A_mlp + L_moe · A_moe', 'bytes', ap);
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
        ['mlp', t('Dense MLP'), v.P_mlp_all], ['moe', t('MoE experts'), v.P_moe_all], ['norm', t('Norms'), v.P_norm_all],
        ['head', 'LM head', v.P_head],
      ],
      inf: [['w', t('Weights'), v.M_w_inf], ['kv', 'KV cache', v.M_kv]],
      train: [
        ['w', t('Weights'), v.M_w], ['master', t('Master weights'), v.M_master], ['g', t('Gradients'), v.M_g],
        ['opt', t('Optimizer'), v.M_opt], ['adapter', t('Adapter'), v.M_adapter], ['act', t('Activations'), v.A_layers],
        ['logits', t('Logits'), v.A_logits], ['ovh', t('Overhead'), v.M_ovh],
      ],
    },
    totals: { params: v.P_total, inf: v.M_inf, train: v.M_train },
  };
}
