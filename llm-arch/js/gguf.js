// Read the architecture of a model from the header of a GGUF file (llama.cpp format),
// for repos that ship GGUF files and no config.json. Only the header is downloaded:
// metadata key/values and the tensor list with shapes, never the weights.
// Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

import { normalizeArch, cleanText, unsupportedReason, UNSUPPORTED_GGUF, NOTES } from './model.js';
import { msg, LocError } from './i18n.js';

export class NeedMoreBytes extends Error {}

// Parse the header. Throws NeedMoreBytes when `buf` ends before the tensor list does.
// Arrays are kept as { count, head } (first few values) so token lists stay cheap.
export function parseGGUF(buf) {
  const dv = new DataView(buf.buffer ?? buf, buf.byteOffset ?? 0, buf.byteLength);
  let p = 0;
  const need = (n) => { if (p + n > dv.byteLength) throw new NeedMoreBytes(`GGUF header is longer than ${dv.byteLength} bytes`); };
  const u32 = () => { need(4); const v = dv.getUint32(p, true); p += 4; return v; };
  const u64 = () => { need(8); const v = Number(dv.getBigUint64(p, true)); p += 8; return v; };
  const str = () => {
    const n = u64();
    need(n);
    const s = new TextDecoder().decode(new Uint8Array(dv.buffer, dv.byteOffset + p, n));
    p += n;
    return s;
  };
  const SIZES = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
  const scalar = (t) => {
    need(SIZES[t]);
    let v;
    switch (t) {
      case 0: v = dv.getUint8(p); break;
      case 1: v = dv.getInt8(p); break;
      case 2: v = dv.getUint16(p, true); break;
      case 3: v = dv.getInt16(p, true); break;
      case 4: v = dv.getUint32(p, true); break;
      case 5: v = dv.getInt32(p, true); break;
      case 6: v = dv.getFloat32(p, true); break;
      case 7: v = dv.getUint8(p) !== 0; break;
      case 10: v = Number(dv.getBigUint64(p, true)); break;
      case 11: v = Number(dv.getBigInt64(p, true)); break;
      case 12: v = dv.getFloat64(p, true); break;
      default: throw new LocError('GGUF: unknown value type {t}.', { t });
    }
    p += SIZES[t];
    return v;
  };
  const value = (t) => {
    if (t === 8) return str();
    if (t === 9) {
      const et = u32();
      const count = u64();
      const head = [];
      if (et === 8) {
        for (let i = 0; i < count; i++) { const s = str(); if (i < 8) head.push(s); }
      } else if (et in SIZES) {
        need(count * SIZES[et]);
        for (let i = 0; i < Math.min(count, 64); i++) head.push(scalar(et));
        p += (count - Math.min(count, 64)) * SIZES[et];
      } else {
        throw new LocError('GGUF: nested arrays are not supported.');
      }
      return { count, head };
    }
    return scalar(t);
  };

  need(4);
  if (dv.getUint32(0, true) !== 0x46554747) throw new LocError('Not a GGUF file (bad magic).');
  p = 4;
  const version = u32();
  if (version < 2) throw new LocError('GGUF version {version} is too old.', { version });
  const nTensors = u64();
  const nKv = u64();
  const kv = {};
  for (let i = 0; i < nKv; i++) {
    const key = str();
    kv[key] = value(u32());
  }
  const tensors = [];
  for (let i = 0; i < nTensors; i++) {
    const name = str();
    const nd = u32();
    const shape = [];
    for (let j = 0; j < nd; j++) shape.push(u64());
    u32(); // type
    u64(); // offset
    tensors.push({ name, shape });
  }
  return { version, kv, tensors, headerBytes: p };
}

// Tensor names the formulas cover (llama.cpp naming).
// token_embd_norm is LFM2's final norm. MLA: attn_q_a/q_b/kv_a_mqa/kv_b (or kv_b split into k_b and v_b).
const KNOWN = /^(token_embd|token_embd_norm|output|output_norm|position_embd)\.(weight|bias)$|^blk\.\d+\.(attn_norm|attn_norm_2|ffn_norm|post_attention_norm|post_ffw_norm|attn_q|attn_k|attn_v|attn_qkv|attn_output|attn_q_norm|attn_k_norm|attn_q_a|attn_q_a_norm|attn_q_b|attn_kv_a_mqa|attn_kv_a_norm|attn_kv_b|attn_k_b|attn_v_b|shortconv\.(in_proj|conv|out_proj)|exp_probs_b|ffn_gate|ffn_up|ffn_down|ffn_gate_inp|ffn_(gate|up|down)_(exps|shexp))\.(weight|bias)$/;
const numel = (t) => t.shape.reduce((a, b) => a * b, 1);
const first = (v) => (v && typeof v === 'object' ? Math.max(...v.head) : v);

// Families (general.architecture) whose order of operations was checked. For any other, sizes come from the
// file, but nothing in the header says whether blocks are parallel or which constants apply.
const CHECKED = /^(llama|qwen2|qwen2moe|qwen3|qwen3moe|gemma|gemma2|gemma3|phi2|phi3|olmo2|smollm3|exaone4|granite|gpt2|starcoder|starcoder2|gptneox|falcon|command-r|cohere2|stablelm|lfm2|lfm2moe|deepseek2)$/;

// Turn a parsed header into the calculator's architecture.
// GGUF stores shapes innermost first: token_embd.weight is [d, V], ffn_up.weight is [d, ff].
export function archFromGGUF({ kv, tensors }, name) {
  const warnings = [];
  // Untrusted text from the file: bounded before it reaches any message.
  const a = cleanText(kv['general.architecture'], '?', 60);
  const get = (k) => first(kv[`${a}.${k}`]);
  const T = Object.fromEntries(tensors.map((t) => [t.name, t]));
  const has = (n) => n in T;

  const why = unsupportedReason(a, UNSUPPORTED_GGUF);
  if (why) throw new LocError(...why);
  if (tensors.some((t) => /ssm_|time_mix|conv1d/.test(t.name))) {
    throw new LocError('{a}: not a pure Transformer (state-space or recurrent layers), not supported.', { a });
  }
  const emb = T['token_embd.weight'];
  if (!emb) throw new LocError('GGUF has no token_embd.weight tensor.');
  const d = get('embedding_length') ?? emb.shape[0];
  const V = emb.shape[1];
  const L = get('block_count');
  const n_q = get('attention.head_count');
  const n_kv = get('attention.head_count_kv') ?? n_q;
  if (!L || !n_q) throw new LocError('GGUF metadata lacks {a}.block_count or {a}.attention.head_count.', { a });
  // The first layer may be a short-conv layer: look up attention tensors in any layer.
  const any = (suffix) => tensors.find((t) => t.name.startsWith('blk.') && t.name.endsWith(`.${suffix}`));
  const q = any('attn_q.weight');
  const mla = Boolean(any('attn_kv_a_mqa.weight'));
  const d_rope = mla ? get('rope.dimension_count') ?? 0 : 0;
  // Newer llama.cpp conversions store the MLA head sizes under *_mla (key_length then is kv_lora + d_rope).
  const keyLen = (mla && get('attention.key_length_mla')) || get('attention.key_length');
  const d_h = mla ? keyLen : keyLen ?? (q ? q.shape[1] / n_q : d / n_q);
  const mlaFields = mla ? {
    attn: 'mla', q_lora: get('attention.q_lora_rank') ?? 0, kv_lora: get('attention.kv_lora_rank'),
    d_rope, d_nope: keyLen - d_rope, d_v: (get('attention.value_length_mla') || get('attention.value_length')),
  } : {};
  const L_conv = tensors.filter((t) => /^blk\.\d+\.shortconv\.in_proj\.weight$/.test(t.name)).length;
  const conv = any('shortconv.conv.weight');
  // A fused Q/K/V tensor hides the split; it is fine when its width equals (n_q + 2 · n_kv) · d_h.
  const qkv = T['blk.0.attn_qkv.weight'];
  const qkvWidth = (n_q + 2 * n_kv) * (get('attention.key_length') ?? d / n_q);
  if (qkv && qkv.shape[1] !== qkvWidth) {
    warnings.push(msg('Fused QKV tensor is {w} wide, but the metadata heads give (n_q + 2 · n_kv) · d_h = {exp}: check the attention fields.', { w: qkv.shape[1], exp: qkvWidth }));
  }

  const qn = any('attn_q_norm.weight');
  const qk_norm = !qn ? 'none' : numel(qn) === d_h ? 'per_head' : 'full';
  const norm = has('blk.0.attn_norm.bias') ? 'layernorm' : /^(command-r|cohere2)$/.test(a) ? 'layernorm_w' : 'rmsnorm';
  // Block norms only: QK-norm and the MLA latent norms belong to the attention formula.
  const N_norm = tensors.filter((t) => /^blk\.0\.\w*norm(_2)?\.weight$/.test(t.name) && !/attn_(q|k|q_a|kv_a)_norm/.test(t.name)).length;

  // Not in the header, except for GPT-NeoX: families whose attention and MLP run side by side in llama.cpp.
  const parallel = a === 'gptneox' ? get('use_parallel_residual') !== false
    : a === 'stablelm' ? !has('blk.0.ffn_norm.weight') : /^(falcon|phi2|command-r|cohere2)$/.test(a);
  const ropeDim = /^(gptneox|stablelm|phi2)$/.test(a) ? get('rope.dimension_count') ?? 0 : 0;

  const up = T['blk.0.ffn_up.weight'];
  // Phi-3 and Phi-4 keep gate and up in one tensor, twice as wide.
  const fusedGate = a === 'phi3' && up && !has('blk.0.ffn_gate.weight') && up.shape[1] === 2 * get('feed_forward_length');
  const mlp = fusedGate || has('blk.0.ffn_gate.weight') || has('blk.0.ffn_gate_exps.weight') ? 'gated' : 'standard';
  // Dense layers keep ffn_up; MoE layers have a router (ffn_gate_inp) and stacked experts.
  const moeLayers = tensors.filter((t) => /^blk\.\d+\.ffn_gate_inp\.weight$/.test(t.name)).length;
  const ffDense = tensors.find((t) => /^blk\.\d+\.ffn_up\.weight$/.test(t.name));
  const ff = ffDense ? ffDense.shape[1] / (fusedGate ? 2 : 1) : first(get('feed_forward_length')) ?? 4 * d;
  const exps = tensors.find((t) => /^blk\.\d+\.ffn_up_exps\.weight$/.test(t.name));
  const shexp = tensors.find((t) => /^blk\.\d+\.ffn_up_shexp\.weight$/.test(t.name));

  const arch = normalizeArch({
    name: name ?? kv['general.name'] ?? a,
    V, d, L, P: get('context_length') ?? 4096,
    n_q, n_kv, d_h, ...mlaFields,
    qkv_bias: Boolean(any('attn_q.bias') || any('attn_qkv.bias')),
    o_bias: Boolean(any('attn_output.bias')),
    qk_norm, W: 0, L_swa: 0,
    L_conv, k_conv: conv ? conv.shape[0] : get('shortconv.l_cache') ?? 3,
    mlp, ff, mlp_bias: up ? has('blk.0.ffn_up.bias') : false,
    // GGUF does not name the activation; these families use GELU, the rest SiLU.
    act: /^(gemma|gpt2|phi2|starcoder|bloom|falcon|gptneox|gpt_neox)/.test(a) ? 'gelu' : 'silu',
    E: exps ? exps.shape[2] : 0,
    k: exps ? get('expert_used_count') ?? 0 : 0,
    ff_e: exps ? exps.shape[1] : 0,
    S: shexp ? 1 : 0, ff_s: shexp ? shexp.shape[1] : 0,
    L_moe: moeLayers,
    router_bias: Boolean(any('exp_probs_b.bias')),
    // MTP modules are left out of GGUF conversions (llama.cpp does not run them).
    n_mtp: 0,
    // Post-norm models (OLMo 2) have no norm in front of attention.
    norm, N_norm, norm_pos: N_norm === 2 && !has('blk.0.attn_norm.weight') && has('blk.0.post_attention_norm.weight') ? 'post' : 'pre',
    pos: has('position_embd.weight') ? 'learned' : 'rope',
    tie: !has('output.weight'),
    // Not in the header: steps these families run by definition, as llama.cpp hard-codes them.
    scaling: /^(command-r|cohere2)$/.test(a) ? 'logits' : a === 'gemma2' ? 'caps' : /^gemma3?$/.test(a) ? 'emb' : 'none',
    q_scale: (a === 'gemma2' && L === 46) || (a === 'gemma3' && L === 62) ? d / n_q : 0, // the 27B models
    L_norope: a === 'smollm3' || a === 'cohere2' || (a === 'exaone4' && L === 64) ? Math.floor(L / 4) : 0,
    parallel, head_bias: has('output.bias'), rope_dim: ropeDim < d_h ? ropeDim : 0,
  });
  if (!CHECKED.test(a)) {
    warnings.push(msg('Unknown GGUF family "{a}": sizes are read from the file, but the order of operations, the norms and constant multipliers are assumed to be like Llama. The count can be exact and the diagrams still wrong.', { a }));
    if (N_norm === 1) warnings.push(msg('One norm per layer usually means attention and MLP in parallel: check the field "Attention and MLP in parallel".'));
  }
  if (a === 'olmo') warnings.push(NOTES.olmoNorm());
  if (any('ffn_gate_inp_shexp.weight')) warnings.push(NOTES.sharedGate());
  if (a === 'granite') warnings.push(NOTES.granite());
  if (mla && get('rope.scaling.yarn_log_multiplier')) warnings.push(NOTES.yarn());
  if (qk_norm === 'full' && /^(stablelm|command-r|cohere2)$/.test(a)) warnings.push(NOTES.qkNormPerHead());
  if (kv[`${a}.attention.sliding_window`]) warnings.push(msg('The GGUF declares a sliding window, but not which layers use it: KV cache is counted at full length.'));
  const params = tensors.reduce((s, t) => s + numel(t), 0);
  // Tensors the calculator has no formula for (e.g. per-layer scalars of a custom block).
  const groups = {};
  for (const t of tensors.filter((x) => !KNOWN.test(x.name))) {
    const g = cleanText(t.name.replace(/^blk\.\d+\./, '').replace(/\.(weight|bias)$/, ''), '?', 60);
    groups[g] = groups[g] ?? { tensors: 0, params: 0 };
    groups[g].tensors++;
    groups[g].params += numel(t);
  }
  const extra = Object.entries(groups).slice(0, 20).map(([g, x]) => msg('{g} ({tensors} tensors, {params} values)', { g, ...x }));
  const extraParams = Object.values(groups).reduce((s, x) => s + x.params, 0);
  return { arch, warnings, params, extra, extraParams };
}

// Download just enough of a GGUF file to parse its header: 2 MiB, then doubling up to 64 MiB, each
// request fetching only the bytes not yet read. Only a 206 (partial) answer is accepted: a server that
// ignores Range would send the whole weight file, so that request is cancelled at once.
export async function fetchGGUFHeader(url, { fetchFn = fetch } = {}) {
  let buf = new Uint8Array(0);
  for (let size = 2 ** 21; size <= 2 ** 26; size *= 2) {
    const ctrl = new AbortController();
    const res = await fetchFn(url, { headers: { Range: `bytes=${buf.length}-${size - 1}` }, signal: ctrl.signal });
    if (res.status === 416) throw new LocError('GGUF header is truncated: the file ends before the tensor list does.');
    if (res.status !== 206) {
      ctrl.abort();
      throw res.ok ? new LocError('The server ignored the byte-range request; the calculator never downloads whole weight files.') : new LocError('GGUF download: HTTP {status}', { status: res.status });
    }
    const part = new Uint8Array(await res.arrayBuffer());
    const next = new Uint8Array(buf.length + part.length);
    next.set(buf);
    next.set(part, buf.length);
    buf = next;
    try {
      return { ...parseGGUF(buf), fetched: buf.byteLength };
    } catch (err) {
      // A short read means the file ended: the header really is broken.
      if (!(err instanceof NeedMoreBytes) || buf.byteLength < size) throw err;
    }
  }
  throw new LocError('GGUF header is larger than 64 MiB.');
}

// A model split into shards (name-00001-of-00003.gguf) lists its tensors across all of them:
// read every shard's header and merge the tensor lists. urlOf(file) gives a shard's URL.
export async function fetchGGUFModel(file, urlOf, opts) {
  const first = await fetchGGUFHeader(urlOf(file), opts);
  const n = Number(first.kv['split.count'] ?? 1);
  const out = { ...first, shards: 1 };
  if (n <= 1) return out;
  const m = file.match(/-(\d{5})-of-(\d{5})\.gguf$/);
  if (!m || n > 256) return { ...out, splitWarning: msg("This GGUF is split into {n} shards, but the shard names are not standard: only the first shard's tensors are counted.", { n }) };
  for (let k = 2; k <= n; k++) {
    const h = await fetchGGUFHeader(urlOf(file.replace(m[0], `-${String(k).padStart(5, '0')}-of-${m[2]}.gguf`)), opts);
    out.tensors = out.tensors.concat(h.tensors);
    out.fetched += h.fetched;
  }
  out.shards = n;
  return out;
}

// Prefer an unquantized file, and the first shard of a split model.
export function pickGGUF(files) {
  const ggufs = files.filter((f) => f.endsWith('.gguf') && !/mmproj/i.test(f));
  if (!ggufs.length) return null;
  const firstShard = (f) => !/-\d{5}-of-\d{5}\.gguf$/.test(f) || /-00001-of-\d{5}\.gguf$/.test(f);
  const pool = ggufs.filter(firstShard);
  return pool.find((f) => /bf16/i.test(f)) ?? pool.find((f) => /f16/i.test(f)) ?? pool.find((f) => /f32/i.test(f)) ?? pool[0];
}
