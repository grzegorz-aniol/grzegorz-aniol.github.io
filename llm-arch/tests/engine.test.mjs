// Run: node --test tests/
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { evaluate, substitute, fmtNum } from '../js/expr.js';
import { fromHFConfig, normalizeArch, effectiveArch, explainHFCount, unsupportedReason } from '../js/model.js';
import { compute, normSlots, archTags, DEFAULT_SCENARIO } from '../js/engine.js';

const presets = JSON.parse(readFileSync(new URL('../data/presets.json', import.meta.url)));
const preset = (name) => presets.find((p) => p.name === name).arch;
const row = (rows, id) => rows.find((r) => r.id === id);
const sc = (over = {}) => ({ ...DEFAULT_SCENARIO, ...over });

test('evaluator: precedence, unicode operators, functions', () => {
  assert.equal(evaluate('2 + 3 · 4', {}), 14);
  assert.equal(evaluate('(2 + 3) × 4 − 1', {}), 19);
  assert.equal(evaluate('min(T, W) / 2', { T: 10, W: 4 }), 2);
  assert.throws(() => evaluate('a + 1', {}), /Unknown symbol/);
  assert.equal(substitute('V · d + min(T, W)', { V: 151936, d: 4096, T: 1, W: 2 }), '151 936 · 4 096 + min(1, 2)');
});

test('parameter count matches the Hugging Face safetensors count for every preset', () => {
  for (const p of presets) {
    const ours = compute(normalizeArch(p.arch), sc()).totals.params;
    let expected = p.hf_params;
    if (p.hf_note?.includes('tied LM head')) expected -= p.arch.V * p.arch.d;
    if (p.hf_note?.includes('causal-mask')) expected -= p.arch.L * p.arch.P * p.arch.P;
    if (p.hf_note?.includes('RoPE inv_freq buffers for every layer')) expected -= p.arch.L * (p.arch.rope_dim / 2);
    assert.equal(ours, expected, p.name);
  }
});

test('every numeric row has a finite value and a formula', () => {
  for (const p of presets) {
    const r = compute(normalizeArch(p.arch), sc({ method: 'qlora' }));
    for (const x of [...r.props, ...r.params, ...r.inf, ...r.train]) {
      if (x.unit === 'text') continue;
      assert.ok(Number.isFinite(x.value), `${p.name} ${x.id}`);
      assert.ok(x.formula && x.subst, `${p.name} ${x.id}`);
    }
  }
});

test('Qwen3 8B KV cache: 147 456 B per token, 4.5 GiB at 32K tokens', () => {
  const r = compute(preset('Qwen3 8B'), sc({ T: 32768 }));
  assert.equal(row(r.inf, 'kv_tok').value, 36 * 8 * 128 * 2 * 2);
  assert.equal(row(r.inf, 'M_kv').value, 4.5 * 2 ** 30);
});

test('sliding window caps the cache of sliding layers (Gemma 3 1B: 22 of 26 layers, W = 512)', () => {
  const a = preset('Gemma 3 1B');
  assert.equal(a.L_swa, 22);
  assert.equal(a.W, 512);
  const r = compute(a, sc({ T: 8192 }));
  assert.equal(row(r.inf, 'M_kv').value, 2 * 1 * 256 * 2 * (4 * 8192 + 22 * 512));
});

test('MoE active parameters: Qwen3 30B-A3B is about 3.3B active', () => {
  const r = compute(preset('Qwen3 30B-A3B'), sc());
  const active = row(r.params, 'P_active').value;
  assert.ok(active > 3.2e9 && active < 3.4e9, String(active));
});

test('full training with AdamW and BF16 autocast keeps 16 bytes of state per parameter', () => {
  const a = preset('Llama 3.1 8B');
  const r = compute(a, sc({ method: 'full', prec: 'amp', opt: 'adamw' }));
  const P = r.totals.params;
  const states = ['M_w', 'M_master', 'M_g', 'M_opt'].reduce((s, id) => s + row(r.train, id).value, 0);
  assert.equal(states, 16 * P);
});

test('LoRA trainable parameters for Llama 3.1 8B, r = 16 on all linear layers', () => {
  const r = compute(preset('Llama 3.1 8B'), sc({ method: 'lora', r: 16 }));
  // Known PEFT figure for this setup: 41 943 040 trainable parameters.
  assert.equal(row(r.train, 'P_train').value, 41943040);
});

test('QLoRA stores linear weights in about 4.127 bits', () => {
  const a = preset('Llama 3.1 8B');
  const r = compute(a, sc({ method: 'qlora', dq: true }));
  const lin = row(r.train, 'P_lin').value;
  assert.equal(row(r.train, 'M_w').value, lin * 4.127 / 8 + (r.totals.params - lin) * 2);
});

test('gradient checkpointing reduces activation memory', () => {
  const a = preset('Qwen3 8B');
  const off = row(compute(a, sc({ ckpt: false })).train, 'A_layers').value;
  const on = row(compute(a, sc({ ckpt: true })).train, 'A_layers').value;
  assert.ok(on < off / 5);
});

test('unsupported architectures are rejected with a reason', () => {
  assert.throws(() => fromHFConfig({ model_type: 'deepseek_v32', hidden_size: 1, num_hidden_layers: 1, num_attention_heads: 1, vocab_size: 1, kv_lora_rank: 512 }), /not supported/);
  assert.throws(() => fromHFConfig({ model_type: 'mistral', hidden_size: 1, num_hidden_layers: 1, num_attention_heads: 1, vocab_size: 1, kv_lora_rank: 512 }), /MLA/);
  assert.throws(() => fromHFConfig({ model_type: 'qwen3_next', hidden_size: 1, num_hidden_layers: 1, num_attention_heads: 1, vocab_size: 1 }), /not supported/);
});

test('typed values are stored as typed; limits between fields apply only in compute (R17)', () => {
  // Typing L = 48 one key at a time passes through L = 4: L_moe must survive that.
  const a = preset('Qwen3 30B-A3B');
  const mid = normalizeArch({ ...a, L: 4 });
  assert.equal(mid.L_moe, a.L_moe);
  assert.equal(compute(normalizeArch({ ...mid, L: 48 }), sc()).totals.params, compute(a, sc()).totals.params);
  // W = 0 then back to 512 keeps L_swa.
  const g = preset('Gemma 3 1B');
  assert.equal(normalizeArch({ ...normalizeArch({ ...g, W: 0 }), W: 512 }).L_swa, 22);
  // The effective architecture applies the limits and says so.
  const { arch, notes } = effectiveArch(normalizeArch({ ...a, k: 200, L_moe: 99, n_kv: 0 }));
  assert.deepEqual([arch.k, arch.L_moe, arch.n_kv], [a.E, a.L, 1]);
  assert.equal(notes.length, 3);
  const r = compute(normalizeArch({ ...a, k: 200 }), sc());
  assert.equal(row(r.props, 'active_experts').value, 100);
});

test('select and boolean fields accept only their own values', () => {
  const a = normalizeArch({ norm: '<img src=x onerror=alert(1)>', tie: 'yes', V: '1e3', d: -5, L: 'abc', name: 42 });
  assert.equal(a.norm, 'rmsnorm');
  assert.equal(a.tie, true);
  assert.deepEqual([a.V, a.d, a.L, a.name], [1000, 0, 32, 'Custom']);
});

test('model spec: export then import gives the same model, edits included (R22)', async () => {
  const { exportSpec, importSpec } = await import('../js/spec.js');
  const orig = normalizeArch({ ...preset('Qwen3 8B'), name: 'Qwen3 8B' });
  const m = { orig, arch: { ...orig, L: 40, qk_norm: 'none' }, kind: 'hf', repo: 'Qwen/Qwen3-8B', hf_params: 8190735360, count_src: null, hf_note: null };
  const spec = JSON.parse(JSON.stringify(exportSpec(m)));
  assert.deepEqual(spec.edited, { L: 40, qk_norm: 'none' });
  const back = importSpec(spec);
  assert.deepEqual(back.orig, orig);
  assert.deepEqual(back.arch, m.arch);
  assert.deepEqual([back.kind, back.repo, back.hf_params, back.warnings], ['hf', 'Qwen/Qwen3-8B', 8190735360, []]);
});

test('pasted text is untrusted: hostile or malformed specs are rejected or neutralised (R24)', async () => {
  const { importSpec, readPasted, SPEC_FORMAT } = await import('../js/spec.js');
  const base = { format: SPEC_FORMAT, version: 1, loaded: { ...preset('Qwen3 8B') } };
  delete base.loaded.name;
  const evil = '"><img src=x onerror=alert(1)>';
  // Wrong types or values anywhere in the architecture: rejected with the field named.
  for (const [k, v] of [['L', evil], ['L', -1], ['L', 1.5], ['L', 1e13], ['norm', evil], ['tie', 'true']]) {
    assert.throws(() => importSpec({ ...base, loaded: { ...base.loaded, [k]: v } }), new RegExp(`loaded\\.${k}`), `${k}=${v}`);
  }
  assert.throws(() => importSpec({ ...base, edited: { d: evil } }), /edited\.d/);
  assert.throws(() => importSpec({ ...base, version: 2 }), /version 2/);
  // Free text is bounded and kept as plain text (the page escapes it); bad repos and references are dropped.
  const m = importSpec({ ...base, name: evil + 'x'.repeat(500), source: { kind: evil, repo: 'a/b"><script>' },
    reference: { params: evil, note: evil }, loaded: { ...base.loaded, ...JSON.parse('{"__proto__": {"polluted": 1}, "extra": 1}') } });
  assert.equal(m.arch.name.length, 120);
  assert.deepEqual([m.kind, m.repo, m.hf_params, m.hf_note], ['spec', null, null, null]);
  for (const repo of ['../evil', 'a/..', '-a/b', 'a/.b', 'a/b/c']) assert.equal(importSpec({ ...base, source: { repo } }).repo, null, repo);
  assert.equal({}.polluted, undefined);
  assert.match(m.warnings.join(' '), /Unknown fields ignored: 2/);
  // Detection of what was pasted.
  assert.equal(readPasted(JSON.stringify(base)).kind, 'spec');
  assert.equal(readPasted('{"model_type":"llama","hidden_size":8}').kind, 'config');
  assert.throws(() => readPasted('not json'), /not valid JSON/);
  assert.throws(() => readPasted('[1,2]'), /neither/);
  assert.throws(() => readPasted('x'.repeat(2 ** 20 + 1)), /1 MiB/);
});

test('llm-arch.bundle.js is up to date with js/ and data/ (run node tools/build.mjs)', async () => {
  const { bundle } = await import('../tools/build.mjs');
  const src = readFileSync(new URL('../llm-arch.bundle.js', import.meta.url), 'utf8');
  assert.equal(src, bundle());
  // Modules are checked one by one; the bundle must also compile as a whole.
  const { Script } = await import('node:vm');
  assert.doesNotThrow(() => new Script(src));
});

test('owner listing keeps full-precision language models only', async () => {
  const { filterOwnerModels } = await import('../js/hub.js');
  const raw = [
    { id: 'Qwen/Qwen3-8B', pipeline_tag: 'text-generation', tags: ['safetensors'], safetensors: { total: 8 } },
    { id: 'Qwen/Qwen3-8B-GGUF', pipeline_tag: 'text-generation', tags: ['gguf'] },
    { id: 'Qwen/Qwen3-8B-FP8', pipeline_tag: 'text-generation', tags: ['safetensors'] },
    { id: 'unsloth/Qwen3-8B-unsloth-bnb-4bit', pipeline_tag: 'text-generation', tags: ['safetensors'] },
    { id: 'x/some-lora', pipeline_tag: 'text-generation', tags: ['safetensors', 'peft'] },
    { id: 'x/tok', tags: ['tokenizer'] },
    { id: 'Qwen/Qwen3-Embedding-8B', pipeline_tag: 'feature-extraction', tags: ['safetensors'] },
    { id: 'LiquidAI/LFM2-1.2B', pipeline_tag: 'text-generation', tags: ['safetensors', 'lfm2'] },
  ];
  const out = filterOwnerModels(raw);
  assert.deepEqual(out.map((m) => m.id), ['Qwen/Qwen3-8B', 'LiquidAI/LFM2-1.2B']);
  assert.equal(out[1].unsupported, false);
});

test('model list: text LLMs only, most downloaded first, cut to top N', async () => {
  const { filterOwnerModels, selectModels } = await import('../js/hub.js');
  const m = (id, pipeline_tag, downloads) => ({ id, pipeline_tag, downloads, tags: ['safetensors'] });
  const models = filterOwnerModels([
    m('Qwen/Qwen3-8B', 'text-generation', 500), m('Qwen/Qwen3-0.6B', 'text-generation', 900),
    m('Qwen/Qwen3-TTS-1.7B', 'text-generation', 9999), m('Qwen/Qwen2.5-VL-7B-Instruct', 'image-text-to-text', 800),
    m('Qwen/Qwen3-32B', 'text-generation', 100),
  ]);
  const llm = selectModels(models, { top: 2 });
  assert.equal(llm.matching, 3);
  assert.deepEqual(llm.shown.map((x) => x.name), ['Qwen3-0.6B', 'Qwen3-8B']);
  // The most downloaded are kept, then shown in natural name order.
  assert.deepEqual(selectModels(models, { top: 0 }).shown.map((x) => x.name), ['Qwen3-0.6B', 'Qwen3-8B', 'Qwen3-32B']);
});

test('natural sort: numbers in names compare as numbers, case ignored', async () => {
  const { naturalCompare, OWNERS } = await import('../js/hub.js');
  const names = ['Qwen3-14B', 'qwen3-4B', 'Qwen3-0.6B', 'Llama 3.2 1B', 'Llama 3.1 8B', 'Qwen3-32B'];
  assert.deepEqual(names.sort(naturalCompare), ['Llama 3.1 8B', 'Llama 3.2 1B', 'Qwen3-0.6B', 'qwen3-4B', 'Qwen3-14B', 'Qwen3-32B']);
  assert.deepEqual(OWNERS, ['LiquidAI', 'Qwen', 'SlayerLab', 'speakleash', 'unsloth']);
});

// Build a minimal GGUF v3 header: metadata and tensor infos, no tensor data.
function ggufBytes(kv, tensors) {
  const parts = [];
  const u32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32LE(v); parts.push(b); };
  const u64 = (v) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v)); parts.push(b); };
  const str = (s) => { const b = Buffer.from(s); u64(b.length); parts.push(b); };
  parts.push(Buffer.from('GGUF'));
  u32(3); u64(tensors.length); u64(Object.keys(kv).length);
  for (const [k, v] of Object.entries(kv)) {
    str(k);
    if (typeof v === 'string') { u32(8); str(v); }
    else if (Array.isArray(v)) { u32(9); u32(8); u64(v.length); v.forEach(str); }
    else { u32(4); u32(v); }
  }
  for (const [name, shape] of tensors) { str(name); u32(shape.length); shape.forEach(u64); u32(0); u64(0); }
  return new Uint8Array(Buffer.concat(parts));
}

test('GGUF header: architecture and exact parameter count from the tensor list', async () => {
  const { parseGGUF, archFromGGUF, NeedMoreBytes, pickGGUF } = await import('../js/gguf.js');
  const d = 64, V = 100, ff = 160, L = 2, dh = 16;
  const tensors = [['token_embd.weight', [d, V]], ['output_norm.weight', [d]]];
  for (let i = 0; i < L; i++) {
    tensors.push(
      [`blk.${i}.attn_norm.weight`, [d]], [`blk.${i}.ffn_norm.weight`, [d]],
      [`blk.${i}.attn_q.weight`, [d, 4 * dh]], [`blk.${i}.attn_k.weight`, [d, 2 * dh]], [`blk.${i}.attn_v.weight`, [d, 2 * dh]],
      [`blk.${i}.attn_output.weight`, [4 * dh, d]], [`blk.${i}.attn_q_norm.weight`, [dh]], [`blk.${i}.attn_k_norm.weight`, [dh]],
      [`blk.${i}.ffn_gate.weight`, [d, ff]], [`blk.${i}.ffn_up.weight`, [d, ff]], [`blk.${i}.ffn_down.weight`, [ff, d]],
    );
  }
  tensors.push(['blk.1.attn_value_residual.weight', [1]]);
  const bytes = ggufBytes({
    'general.architecture': 'toy', 'toy.block_count': L, 'toy.embedding_length': d, 'toy.context_length': 512,
    'toy.attention.head_count': 4, 'toy.attention.head_count_kv': 2, 'tokenizer.ggml.tokens': ['a', 'b', 'c'],
  }, tensors);
  assert.throws(() => parseGGUF(bytes.slice(0, 200)), NeedMoreBytes);
  const { arch, params, extraParams, extra } = archFromGGUF(parseGGUF(bytes), 'toy');
  assert.equal(arch.tie, true);
  assert.equal(arch.mlp, 'gated');
  assert.equal(arch.qk_norm, 'per_head');
  assert.deepEqual([arch.V, arch.d, arch.L, arch.n_q, arch.n_kv, arch.d_h, arch.ff], [V, d, L, 4, 2, dh, ff]);
  assert.equal(extraParams, 1);
  assert.match(String(extra[0]), /attn_value_residual/);
  assert.equal(compute(arch, sc()).totals.params, params - extraParams);

  // A fused QKV tensor of the right width raises no warning; a wrong width does.
  const fused = (w) => ggufBytes({ 'general.architecture': 'toy', 'toy.block_count': 1, 'toy.attention.head_count': 4, 'toy.attention.head_count_kv': 2, 'toy.attention.key_length': dh },
    [['token_embd.weight', [d, V]], ['blk.0.attn_qkv.weight', [d, w]]]);
  assert.ok(!archFromGGUF(parseGGUF(fused(8 * dh)), 'ok').warnings.some((w) => /Fused/.test(String(w))));
  assert.match(String(archFromGGUF(parseGGUF(fused(7 * dh)), 'bad').warnings[0]), /Fused QKV/);
  assert.equal(pickGGUF(['m-Q4_K_M.gguf', 'm-BF16-00001-of-00002.gguf', 'm-BF16-00002-of-00002.gguf', 'mmproj-F16.gguf']), 'm-BF16-00001-of-00002.gguf');
});

test('family fixes: OPT, GPT-BigCode, Qwen2 window, multimodal tie and vision gap', () => {
  // facebook/opt-125m: 125 239 296 parameters (learned positions with 2 extra rows, biases everywhere).
  const opt = fromHFConfig({ model_type: 'opt', hidden_size: 768, num_hidden_layers: 12, num_attention_heads: 12, ffn_dim: 3072,
    vocab_size: 50272, max_position_embeddings: 2048, enable_bias: true, word_embed_proj_dim: 768 }).arch;
  assert.deepEqual([opt.pos, opt.P, opt.qkv_bias, opt.mlp_bias, opt.norm, opt.mlp, opt.tie], ['learned', 2050, true, true, 'layernorm', 'standard', true]);
  assert.equal(compute(opt, sc()).totals.params, 125239296);
  const big = { model_type: 'gpt_bigcode', n_embd: 512, n_layer: 2, n_head: 8, vocab_size: 100 };
  assert.equal(fromHFConfig(big).arch.n_kv, 1);
  assert.equal(fromHFConfig({ ...big, multi_query: false }).arch.n_kv, 8);
  const q2 = { model_type: 'qwen2', hidden_size: 1024, num_hidden_layers: 28, num_attention_heads: 16, vocab_size: 100,
    max_position_embeddings: 32768, sliding_window: 4096, max_window_layers: 21 };
  assert.equal(fromHFConfig({ ...q2, use_sliding_window: true }).arch.L_swa, 7);
  assert.equal(fromHFConfig({ ...q2, use_sliding_window: false }).arch.L_swa, 0);
  const mm = fromHFConfig({ model_type: 'gemma3', tie_word_embeddings: true, text_config: { model_type: 'gemma3_text', hidden_size: 64, num_hidden_layers: 2, num_attention_heads: 2, vocab_size: 10 } });
  assert.equal(mm.arch.tie, true);
  assert.equal(mm.multimodal, true);
  const ex = explainHFCount(mm.arch, 1000, 900, { multimodal: true });
  assert.equal(ex.unexplained, 0);
  assert.match(String(ex.note), /vision/);
});

test('one deny-list for the loader and the model picker (R7, R12)', async () => {
  const { filterOwnerModels } = await import('../js/hub.js');
  for (const mt of ['deepseek_v32', 'deepseek_v4', 'kimi_linear', 'qwen3_next', 'qwen3_5_text', 'nemotron_h', 'lfm3', 'lfm2_vl_audio']) assert.ok(unsupportedReason(mt), mt);
  for (const mt of ['llama', 'qwen2', 'qwen3', 'qwen3_moe', 'gemma3_text', 'gpt_oss', 'glm4_moe', 'deepseek_v2', 'deepseek_v3', 'kimi_k2', 'lfm2', 'lfm2_moe']) assert.equal(unsupportedReason(mt), null, mt);
  assert.throws(() => fromHFConfig({ model_type: 'nemotron_h', hidden_size: 1, num_hidden_layers: 1, num_attention_heads: 1, vocab_size: 1 }), /not supported/);
  const m = (id, extra) => ({ id, pipeline_tag: 'text-generation', tags: ['safetensors'], ...extra });
  const out = Object.fromEntries(filterOwnerModels([
    m('unsloth/DeepSeek-R1-Distill-Qwen-1.5B', { config: { model_type: 'qwen2' }, tags: ['safetensors', 'deepseek'] }),
    m('unsloth/Qwen3-Next-80B-A3B-Instruct', { config: { model_type: 'qwen3_next' } }),
    m('unsloth/DeepSeek-V4-Flash', { tags: ['safetensors', 'deepseek_v4'] }),
    m('speakleash/Bielik-11B-v3.0-Instruct-DFlash', {}),
  ]).map((x) => [x.name, x]));
  assert.equal(out['DeepSeek-R1-Distill-Qwen-1.5B'].unsupported, false);
  assert.equal(out['Qwen3-Next-80B-A3B-Instruct'].unsupported, true);
  assert.equal(out['DeepSeek-V4-Flash'].unsupported, true);
  assert.equal(out['Bielik-11B-v3.0-Instruct-DFlash'].llm, false);
  // Granite 4.0: one model_type for hybrids (-h-) and pure-attention models.
  const g = filterOwnerModels([m('ibm-granite/granite-4.0-1b', { config: { model_type: 'granitemoehybrid' } }), m('ibm-granite/granite-4.0-h-tiny', { config: { model_type: 'granitemoehybrid' } })]);
  assert.deepEqual(g.map((x) => x.unsupported), [false, true]);
  // ibm-granite/granite-4.0-1b: 1 631 750 144 on the Hub; its dense MLP is shared_intermediate_size.
  const gr = fromHFConfig({ model_type: 'granitemoehybrid', hidden_size: 2048, num_hidden_layers: 40, num_attention_heads: 16, num_key_value_heads: 4,
    intermediate_size: 4096, shared_intermediate_size: 4096, num_local_experts: 0, vocab_size: 100352, tie_word_embeddings: true,
    max_position_embeddings: 131072, layer_types: Array(40).fill('attention') });
  assert.equal(compute(gr.arch, sc()).totals.params, 1631750144);
  assert.throws(() => fromHFConfig({ model_type: 'granitemoehybrid', hidden_size: 8, num_hidden_layers: 2, num_attention_heads: 1, vocab_size: 1, layer_types: ['mamba', 'attention'] }), /hybrid/);
});

test('number formatting: one decimal for large non-integers, explicit exponents', () => {
  assert.equal(fmtNum(2147483648.5), '2\u202f147\u202f483\u202f648.5');
  assert.equal(fmtNum(1e22), '1.0000 × 10^22');
});

test('GGUF download: only partial (206) answers, incremental ranges, all shards counted', async () => {
  const { fetchGGUFHeader, fetchGGUFModel } = await import('../js/gguf.js');
  const shard = (k, n, tensors) => ggufBytes({ 'general.architecture': 'toy', 'toy.block_count': 1, 'toy.attention.head_count': 2, 'split.count': n, 'pad': 'x'.repeat(3 * 2 ** 20 * (k === 1)) }, tensors);
  const files = {
    'm-00001-of-00002.gguf': shard(1, 2, [['token_embd.weight', [8, 10]]]),
    'm-00002-of-00002.gguf': shard(2, 2, [['output.weight', [8, 10]]]),
  };
  const ranges = [];
  const fake = (mode) => async (url, { headers }) => {
    const [, from, to] = headers.Range.match(/bytes=(\d+)-(\d+)/).map(Number);
    ranges.push(`${url}:${from}-${to}`);
    const body = files[url].slice(from, to + 1);
    return { status: mode === 'ignore' ? 200 : 206, ok: true, arrayBuffer: async () => body.buffer.slice(body.byteOffset, body.byteOffset + body.byteLength) };
  };
  const model = await fetchGGUFModel('m-00001-of-00002.gguf', (f) => f, { fetchFn: fake('ok') });
  assert.equal(model.shards, 2);
  assert.deepEqual(model.tensors.map((t) => t.name), ['token_embd.weight', 'output.weight']);
  // The 3 MiB first header needs a second request, which starts where the first one ended.
  assert.equal(ranges[0], 'm-00001-of-00002.gguf:0-2097151');
  assert.equal(ranges[1], 'm-00001-of-00002.gguf:2097152-4194303');
  await assert.rejects(fetchGGUFHeader('m-00002-of-00002.gguf', { fetchFn: fake('ignore') }), /ignored the byte-range/);
});

// R21: interface language. Every key the engine, the schematic and the import ask for has a Polish
// entry; symbols and formulas are never translated; messages kept in state follow the language.
test('Polish interface: no missing keys, formulas untouched, messages follow the language', async () => {
  const { setLang, missing, msg, t } = await import('../js/i18n.js');
  const { archDiagram } = await import('../js/viz.js');
  const { opGraph, GROUPS } = await import('../js/opgraph.js');
  const { METHODS, PRECISIONS, OPTIMIZERS } = await import('../js/engine.js');
  const { FIELDS } = await import('../js/model.js');
  const { PL } = await import('../js/i18n_pl.js');
  try {
    setLang('pl');
    missing.clear();
    const base = normalizeArch(preset('Qwen3 8B'));
    const archs = [...presets.map((p) => normalizeArch(p.arch)),
      normalizeArch({ ...base, pos: 'learned', qkv_bias: true, o_bias: true, mlp_bias: true, qk_norm: 'full', mlp: 'standard', tie: false, norm: 'layernorm', N_norm: 4, W: 512, L_swa: 4 }),
      normalizeArch({ ...base, n_kv: 1, E: 8, k: 2, ff_e: 512, S: 1, ff_s: 512, L_moe: 2 }),
      normalizeArch({ ...base, E: 4, k: 9, L_moe: 999, n_kv: 99, L_swa: 999, W: 0, d: 0 }),
      normalizeArch({ ...base, norm_pos: 'post', n_kv: 32 })];
    for (const a of archs) for (const method of Object.keys(METHODS)) for (const prec of Object.keys(PRECISIONS)) for (const opt of Object.keys(OPTIMIZERS)) {
      const r = compute(a, sc({ method, prec, opt, attn: 'eager', loss: 'standard', ckpt: false, dq: false }), { hf_params: 1, count_src: 'gguf', modified: true });
      r.notes.map(String);
      archDiagram(r.arch);
      for (const open of [new Set(), new Set(GROUPS)]) opGraph(r.arch, { open, kvTok: 1 });
    }
    for (const f of FIELDS) [f.label, f.group, ...(f.options ?? []).map((o) => o[1])].forEach((k) => t(k));
    presets.flatMap((p) => p.warnings).forEach((w) => t(w));
    assert.deepEqual([...missing], []);
    const r = compute(base, sc());
    // Labels are Polish, formulas and ids stay as in English.
    assert.equal(row(r.params, 'P_total').label, 'Parametry łącznie');
    assert.equal(row(r.params, 'P_attn').formula, compute(base, sc()).params.find((x) => x.id === 'P_attn').formula);
    // Placeholders survive translation, symbols and names are kept in every entry.
    for (const [en, pl] of Object.entries(PL)) {
      const ph = (s) => (s.match(/\{\w+\}/g) ?? []).sort().join();
      assert.equal(ph(pl), ph(en), en);
      for (const word of ['LoRA', 'QLoRA', 'GQA', 'MoE', 'RoPE', 'KV cache', 'FlashAttention', 'AdamW', 'RMSNorm', 'safetensors', 'n_kv', 'd_h'])
        if (en.includes(word)) assert.ok(pl.includes(word), `${word} kept in: ${en}`);
    }
    // A message created in English is shown in Polish after the switch, and serializes in English.
    setLang('en');
    const m = msg('k = {k} is more than E = {E}: k = E is used.', { k: 9, E: 4 });
    setLang('pl');
    assert.equal(String(m), 'k = 9 jest większe niż E = 4: użyto k = E.');
    assert.equal(JSON.stringify([m]), '["k = 9 is more than E = 4: k = E is used."]');
  } finally {
    setLang('en');
  }
});

// Verifier round 1: MoE layer count without a loop over untrusted L; limit notes keep the typed values.
test('MoE layer count is arithmetic, and limit notes show the typed values', () => {
  const cfg = (over) => ({ model_type: 'qwen3_moe', hidden_size: 8, num_hidden_layers: 48, num_attention_heads: 2, vocab_size: 10, intermediate_size: 16, num_experts: 8, num_experts_per_tok: 2, moe_intermediate_size: 4, ...over });
  assert.equal(fromHFConfig(cfg({})).arch.L_moe, 48);
  // step 2: layers 1, 3, ..., 47 sparse (24); 1 and 5 forced dense; 0 and 99 are not sparse layers anyway.
  assert.equal(fromHFConfig(cfg({ decoder_sparse_step: 2, mlp_only_layers: [0, 1, 5, 5, 99] })).arch.L_moe, 22);
  const t0 = Date.now();
  fromHFConfig(cfg({ num_hidden_layers: 1e12 }));
  assert.ok(Date.now() - t0 < 200, 'huge L must not loop');
  const notes = (over) => effectiveArch(normalizeArch({ ...preset('Qwen3 30B-A3B'), ...over })).notes.map(String);
  assert.deepEqual(notes({ k: 200 }), ['k = 200 is more than E = 128: k = E is used.']);
  assert.deepEqual(notes({ W: 0, L_swa: 22 }), ['W = 0: no sliding window, so L_swa = 22 is ignored.']);
  assert.deepEqual(notes({ n_kv: 40 }), ['n_kv = 40 is more than n_q = 32: n_kv = n_q is used.']);
});

test('short convolutions (LFM2): KV cache on attention layers only, a fixed conv state, config import', () => {
  const a = preset('LFM2 1.2B');
  assert.equal(a.L_conv, 10);
  const r = compute(normalizeArch(a), sc({ T: 1000, B: 2 }));
  // 6 attention layers × 2 · 8 KV heads × 64 × 2 bytes.
  assert.equal(row(r.inf, 'kv_tok').value, 6 * 2 * 8 * 64 * 2);
  assert.equal(row(r.inf, 'M_state').value, 10 * 2048 * 3 * 2 * 2);
  assert.equal(row(r.params, 'P_conv').value, 4 * 2048 * 2048 + 2048 * 3);
  // Layer types from full_attn_idxs; the MLP width derived from block_ff_dim.
  const { arch } = fromHFConfig({ model_type: 'lfm2', vocab_size: 65536, hidden_size: 2048, num_hidden_layers: 16, num_attention_heads: 32, num_key_value_heads: 8,
    full_attn_idxs: [2, 5, 8, 10, 12, 14], conv_L_cache: 3, block_ff_dim: 12288, block_auto_adjust_ff_dim: true, block_ffn_dim_multiplier: 1, block_multiple_of: 256, tie_embedding: true });
  assert.equal(arch.L_conv, 10);
  assert.equal(arch.ff, 8192);
  assert.equal(compute(arch, sc()).totals.params, 1170340608);
});

test('MLA (DeepSeek-V3): latent KV cache, MTP counted in the total but not in active or served weights', () => {
  const a = normalizeArch(preset('DeepSeek-V3 671B'));
  const r = compute(a, sc({ T: 1, B: 1 }));
  assert.equal(row(r.props, 'kv_w').value, 576);
  assert.equal(row(r.inf, 'kv_tok').value, 61 * 576 * 2);
  const mtp = row(r.params, 'P_mtp').value;
  assert.equal(r.totals.params - mtp, 671026419200); // the GGUF total, which has no MTP module
  assert.equal(row(r.inf, 'M_w_inf').value, (r.totals.params - mtp) * 2);
  assert.ok(row(r.params, 'P_active').value < 38e9);
  // Fine-tuning does not load MTP either (verifier round 1): full, LoRA and QLoRA weights exclude it.
  const served = r.totals.params - mtp;
  assert.equal(row(compute(a, sc({ method: 'full' })).train, 'P_train').value, served);
  assert.equal(row(compute(a, sc({ method: 'lora' })).train, 'M_w').value, served * 2);
  const q = compute(a, sc({ method: 'qlora' })).train;
  assert.equal(row(q, 'M_w').value, row(q, 'P_lin').value * (4 + 0.127) / 8 + (served - row(q, 'P_lin').value) * 2);
  // first_k_dense_replace and moe_layer_freq give the MoE layer count without a loop over L.
  const t0 = Date.now();
  const { arch } = fromHFConfig({ model_type: 'deepseek_v3', vocab_size: 10, hidden_size: 8, num_hidden_layers: 1e12, num_attention_heads: 2,
    q_lora_rank: null, kv_lora_rank: 4, qk_nope_head_dim: 2, qk_rope_head_dim: 2, v_head_dim: 2, n_routed_experts: 4, num_experts_per_tok: 2,
    moe_intermediate_size: 4, first_k_dense_replace: 3, moe_layer_freq: 1, intermediate_size: 16 });
  assert.ok(Date.now() - t0 < 200);
  assert.equal(arch.L_moe, 1e12 - 3);
  assert.equal(arch.q_lora, 0);
});

test('GGUF: LFM2 short-conv and DeepSeek MLA tensors map to the same fields as config.json', async () => {
  const { archFromGGUF } = await import('../js/gguf.js');
  const d = 8, V = 16;
  const tn = (name, shape) => ({ name, shape });
  const lfm = [tn('token_embd.weight', [d, V]), tn('token_embd_norm.weight', [d])];
  for (let l = 0; l < 3; l++) {
    lfm.push(tn(`blk.${l}.attn_norm.weight`, [d]), tn(`blk.${l}.ffn_norm.weight`, [d]), tn(`blk.${l}.ffn_gate.weight`, [d, 12]), tn(`blk.${l}.ffn_up.weight`, [d, 12]), tn(`blk.${l}.ffn_down.weight`, [12, d]));
    if (l === 1) lfm.push(tn('blk.1.attn_q.weight', [d, d]), tn('blk.1.attn_k.weight', [d, 4]), tn('blk.1.attn_v.weight', [d, 4]), tn('blk.1.attn_output.weight', [d, d]), tn('blk.1.attn_q_norm.weight', [4]), tn('blk.1.attn_k_norm.weight', [4]));
    else lfm.push(tn(`blk.${l}.shortconv.in_proj.weight`, [d, 3 * d]), tn(`blk.${l}.shortconv.conv.weight`, [3, d]), tn(`blk.${l}.shortconv.out_proj.weight`, [d, d]));
  }
  const g1 = archFromGGUF({ kv: { 'general.architecture': 'lfm2', 'lfm2.block_count': 3, 'lfm2.attention.head_count': 2, 'lfm2.attention.head_count_kv': { head: [0, 1, 0] }, 'lfm2.attention.key_length': 4 }, tensors: lfm }, 'lfm');
  assert.deepEqual([g1.arch.L_conv, g1.arch.k_conv, g1.arch.qk_norm, g1.arch.N_norm, g1.arch.tie], [2, 3, 'per_head', 2, true]);
  assert.equal(compute(g1.arch, sc()).totals.params, g1.params);
  assert.equal(g1.extraParams, 0);

  const ds = [tn('token_embd.weight', [d, V]), tn('output.weight', [d, V]), tn('output_norm.weight', [d]),
    tn('blk.0.attn_norm.weight', [d]), tn('blk.0.ffn_norm.weight', [d]), tn('blk.0.attn_q.weight', [d, 2 * 6]),
    tn('blk.0.attn_kv_a_mqa.weight', [d, 4 + 2]), tn('blk.0.attn_kv_a_norm.weight', [4]), tn('blk.0.attn_kv_b.weight', [4, 2 * (4 + 4)]),
    tn('blk.0.attn_output.weight', [2 * 4, d]), tn('blk.0.ffn_gate.weight', [d, 16]), tn('blk.0.ffn_up.weight', [d, 16]), tn('blk.0.ffn_down.weight', [16, d])];
  const g2 = archFromGGUF({ kv: { 'general.architecture': 'deepseek2', 'deepseek2.block_count': 1, 'deepseek2.attention.head_count': 2, 'deepseek2.attention.kv_lora_rank': 4,
    'deepseek2.attention.key_length': 6, 'deepseek2.attention.value_length': 4, 'deepseek2.rope.dimension_count': 2 }, tensors: ds }, 'ds');
  assert.deepEqual([g2.arch.attn, g2.arch.kv_lora, g2.arch.d_nope, g2.arch.d_rope, g2.arch.d_v, g2.arch.N_norm], ['mla', 4, 4, 2, 4, 2]);
  assert.equal(compute(g2.arch, sc()).totals.params, g2.params);
});

test('architecture labels and older specs without the new fields', async () => {

  const { exportSpec, importSpec } = await import('../js/spec.js');
  const tags = (name, g) => archTags(normalizeArch(preset(name)))[g].map((x) => x.text);
  assert.deepEqual(tags('Gemma 3 1B', 'Attention'), ['MQA', 'QK-norm', 'SWA 512 ×22']);
  assert.deepEqual(tags('Gemma 3 1B', 'MLP / MoE'), ['GeGLU']);
  assert.deepEqual(tags('LFM2 8B-A1B', 'MLP / MoE'), ['SwiGLU', 'MoE 32 top-4', 'MoE 22/24']);
  assert.deepEqual(tags('DeepSeek-V3 671B', 'Embedding and LM head'), ['RoPE', 'untied embeddings', 'MTP ×1']);
  // Every label says what it means.
  for (const p of presets) for (const xs of Object.values(archTags(normalizeArch(p.arch)))) for (const x of xs) assert.ok(x.help.length > 10, `${p.name} ${x.text}`);
  // A spec written before MLA, short conv and MTP existed: no "lacks" warning, neutral defaults.
  const spec = exportSpec({ arch: normalizeArch(preset('Qwen3 8B')), orig: normalizeArch(preset('Qwen3 8B')), kind: 'preset', repo: 'Qwen/Qwen3-8B' });
  for (const k of ['attn', 'q_lora', 'kv_lora', 'd_nope', 'd_rope', 'd_v', 'L_conv', 'k_conv', 'act', 'router_bias', 'n_mtp']) { delete spec.loaded[k]; delete spec.edited?.[k]; }
  const got = importSpec(spec);
  assert.deepEqual(got.warnings, []);
  assert.equal(compute(got.arch, sc()).totals.params, 8190735360);
});

// R32: the operation graph draws every weight the formulas count, per component, for every family.
// Presets and the odd variants the forward pass and its graph must survive.
const graphArchs = () => {
  const base = normalizeArch(preset('Qwen3 8B'));
  const ds = normalizeArch(preset('DeepSeek-V3 671B'));
  const lfm = normalizeArch(preset('LFM2 8B-A1B'));
  return [...presets.map((p) => normalizeArch(p.arch)),
    normalizeArch({ ...base, pos: 'learned', qkv_bias: true, o_bias: true, mlp_bias: true, qk_norm: 'full', mlp: 'standard', norm: 'layernorm', N_norm: 4, W: 512, L_swa: 4 }),
    normalizeArch({ ...base, n_kv: 1, E: 8, k: 2, ff_e: 512, S: 2, ff_s: 256, L_moe: 2, N_norm: 1, mlp_bias: true }),
    normalizeArch({ ...base, N_norm: 0, L_conv: 36 }),
    normalizeArch({ ...base, n_q: 30, n_kv: 8, d_h: 65, scaling: 'caps', norm_pos: 'post' }),
    normalizeArch({ ...ds, n_mtp: 2, norm: 'layernorm', o_bias: true, N_norm: 3 }),
    normalizeArch({ ...ds, pos: 'learned', scaling: 'caps' }),
    normalizeArch({ ...lfm, mlp: 'standard', N_norm: 4, E: 1000, k: 3 }),
    // Parallel blocks: every number and place of norms, MLA and MoE inside, a tied head with a bias.
    ...[0, 1, 2, 3, 4].map((N_norm) => normalizeArch({ ...base, parallel: true, N_norm, rope_dim: 32, L_norope: 5, norm: 'layernorm', head_bias: true })),
    normalizeArch({ ...base, parallel: true, norm_pos: 'post', tie: true, head_bias: true, scaling: 'logits', norm: 'layernorm_w' }),
    normalizeArch({ ...ds, parallel: true, L_moe: 61, N_norm: 1 }),
    normalizeArch({ ...base, parallel: true, L_conv: 36, N_norm: 1 }),
    normalizeArch({ ...lfm, parallel: true }),
    normalizeArch({ ...base, name: '<img src=x>"', n_q: 1e12, d: 1e12, E: 1e12, k: 1e12, L_moe: 2, ff_e: 1e12, d_h: 0 })];
};
const X = (a) => ({ x: ['s', { s: 'd', v: a.d }] });

test('forward pass as data: shapes fit from step to step, parameters and memory add up to the engine rows', async () => {
  const { forwardPass, checkSteps } = await import('../js/steps.js');
  for (const arch of graphArchs()) {
    const r = compute(arch, sc());
    const a = r.arch;
    const P = (id) => row(r.params, id).value;
    const { input, stages, head, mtp } = forwardPass(a);
    // A parallel block is one kind of layer that holds both parts.
    const kinds = Object.fromEntries(stages.flat().flatMap((k) => (k.parts ?? [k.part]).map((p) => [p, k])));
    for (const [what, steps, known] of [['input', input, {}], ...stages.flat().map((k) => [k.part, k.steps, X(a)]), ['head', head, X(a)], ['mtp', mtp, X(a)]]) {
      assert.deepEqual(checkSteps(steps, known), [], `${arch.name}: ${what}`);
    }
    for (const kindsOfStage of stages) assert.equal(kindsOfStage.reduce((n, k) => n + k.n, 0), a.L, `${arch.name}: every layer has one kind per stage`);
    const same = (got, want, what) => assert.ok(Math.abs(got - want) <= want * 1e-12, `${arch.name}: ${what} ${got} vs ${want}`);
    const sum = (steps, slot) => (steps ?? []).filter((s) => s.w?.slot === slot).reduce((n, s) => n + s.params, 0);
    const mixer = kinds.mla ?? kinds.attention;
    same(sum(input, 'emb'), P('P_emb'), 'P_emb');
    same(sum(input, 'pos'), P('P_pos'), 'P_pos');
    same(head.find((s) => s.id === 'head').params, P('P_head'), 'P_head');
    if (mixer) same(sum(mixer.steps, 'attn'), P('P_attn'), 'P_attn');
    if (kinds.conv) same(sum(kinds.conv.steps, 'conv'), P('P_conv'), 'P_conv');
    if (kinds.dense) same(sum(kinds.dense.steps, 'mlp'), P('P_mlp'), 'P_mlp');
    if (kinds.moe) same(sum(kinds.moe.steps, 'moe'), P('P_moe'), 'P_moe');
    if (a.parallel) same(sum(stages[0][0].steps, 'norm'), P('P_norm'), 'P_norm, parallel');
    else for (const m of stages[0]) for (const f of stages[1]) same(sum(m.steps, 'norm') + sum(f.steps, 'norm'), P('P_norm'), `P_norm, ${m.part} + ${f.part}`);
    if (a.n_mtp > 0) same(sum(mtp, 'mtp'), P('P_mtp') / a.n_mtp - P('P_attn') - P('P_moe') - P('P_norm'), 'P_mtp');
    // Every parameter belongs to a component, and the whole model is the sum of its steps.
    const all = (steps) => steps.reduce((n, s) => n + s.params, 0);
    same(all(input) + all(head) + stages.flat().reduce((n, k) => n + k.n * all(k.steps), 0), P('P_total') - P('P_mtp'), 'P_total');
    // Memory kept between tokens.
    if (mixer) same(mixer.steps.filter((s) => s.op === 'keep').reduce((n, s) => n + s.out[1].v, 0), row(r.props, 'kv_w').value, 'kv_w');
    if (kinds.conv) same(kinds.conv.steps.find((s) => s.op === 'keep').values.v, a.d * a.k_conv, 'conv state');
  }
});

test('forward pass as data: the checker finds wrong shapes, order, slices and unread steps', async () => {
  const { forwardPass, checkSteps } = await import('../js/steps.js');
  const a = compute(normalizeArch(preset('DeepSeek-V3 671B')), sc()).arch;
  const broken = (part, change) => {
    const { steps } = forwardPass(a).stages.flat().find((k) => k.part === part);
    return checkSteps(change(steps.map((s) => ({ ...s }))) ?? steps, X(a)).join('; ');
  };
  const edit = (id, over) => (steps) => steps.map((s) => (s.id === id ? { ...s, ...over } : s));
  assert.equal(broken('mla', (s) => s), '');
  assert.match(broken('mla', edit('o', { out: ['s', { s: 'V', v: 5 }] })), /o: linear/);
  assert.match(broken('mla', edit('k_n', { out: ['s', { s: 'd', v: 7 }] })), /kv_b: its parts add up/);
  assert.match(broken('mla', edit('q_h', { copies: 64 })), /q_h: heads/);
  assert.match(broken('mla', (s) => s.filter((x) => x.id !== 'softmax')), /mix: reads softmax before it exists/);
  assert.match(broken('mla', (s) => [...s].reverse()), /before it exists/);
  assert.match(broken('mla', edit('mix', { from: ['mask', 'v_h'] })), /softmax: never read/);
  assert.match(broken('dense', edit('glu', { op: 'times' })), /unknown operation/);
  assert.match(broken('moe', edit('plus', { from: ['sum', 'topk'] })), /plus: add/);
});

test('forward pass as data: the order of operations of every preset, as in the reference modeling code', async () => {
  const { forwardPass } = await import('../js/steps.js');
  // Written by hand from the HF Transformers modeling files (and DeepSeek's own for MTP), not from steps.js.
  const heads = (cap = '') => `q_h k_h v_h scores scale ${cap}mask softmax mix`;
  const rope = 'q_rope k_rope k_cache v_cache';
  const grouped = 'concat_g concat o';
  const GLU = 'gate up act glu down';
  const llama = { attention: `pre q k v ${rope} ${heads()} ${grouped} add`, dense: `pre ${GLU} add` };
  const qkNorm = `pre q k v q_norm q_rope k_norm k_rope k_cache v_cache ${heads()}`;
  const qwen3 = { ...llama, attention: `${qkNorm} ${grouped} add` };
  const lfmConv = 'pre in B C X bx state conv cbx out add';
  const moe = `pre router score topk ${GLU} sum`;
  const mla = (q) => `pre ${q} q_rope kv_a k_r latent k_rope kv_norm k_cache v_cache kv_b k_n v k ${heads()} concat o add`;
  const want = {
    'GPT-2 124M': { input: 'ids emb pos_ids pos emb_pos', attention: `pre q k v k_cache v_cache ${heads()} concat o add`, dense: 'pre up act down add' },
    'Llama 3.2 1B': llama, 'Llama 3.1 8B': llama, 'Mistral 7B v0.1': llama, 'Qwen2.5 7B': llama, 'Phi-4 14B': llama, 'SmolLM3 3B': llama,
    // Attention and the MLP on one input: GPT-NeoX with a norm for each, Phi and Cohere with one for both.
    'Pythia 6.9B': { parallel: `pre q k v ${rope} ${heads()} concat o pre_mlp up act down add add_mlp` },
    'Phi-2 2.7B': { parallel: `pre q k v ${rope} ${heads()} concat o up act down add add_mlp` },
    'Command R 35B': { parallel: `pre q k v ${rope} ${heads()} ${grouped} ${GLU} add add_mlp`, head: 'final_norm head logit_scale probs' },
    'Mixtral 8x7B': { attention: llama.attention, moe: `${moe} add`, score: 'softmax' },
    'Qwen3 0.6B': qwen3, 'Qwen3 8B': qwen3,
    'Qwen3 30B-A3B': { attention: qwen3.attention, moe: `${moe} add`, score: 'softmax' },
    'Gemma 2 9B': { input: 'ids emb emb_scale', attention: `pre q k v ${rope} ${heads('cap ')} ${grouped} post add`, dense: `pre ${GLU} post add`, head: 'final_norm head logit_cap probs' },
    'Gemma 3 1B': { input: 'ids emb emb_scale', attention: `${qkNorm} concat o post add`, dense: `pre ${GLU} post add` },
    'OLMo 2 7B': { attention: `${qkNorm.replace('pre ', '')} concat o post add`, dense: `${GLU} post add` },
    'LFM2 1.2B': { ...qwen3, conv: lfmConv },
    'LFM2 8B-A1B': { ...qwen3, conv: lfmConv, moe: `${moe} add`, score: 'sigmoid' },
    'DeepSeek-V2-Lite 16B': { attention: undefined, mla: mla('q'), dense: llama.dense, moe: `${moe} shared plus add`, score: 'softmax' },
    'DeepSeek-V3 671B': { attention: undefined, mla: mla('q_a q_norm q'), dense: llama.dense, moe: `${moe} shared plus add`, score: 'sigmoid', mtp: 'next_ids emb x_norm emb_norm join proj block norm head' },
  };
  // The Q and K lanes run side by side: which of the two is listed first carries no meaning.
  const tidy = (x) => x.replace('q_rope k_rope', 'ROPE').replace('q_norm q_rope k_norm k_rope', 'QKNORM ROPE');
  for (const { name, arch } of presets) {
    const pass = forwardPass(compute(normalizeArch(arch), sc()).arch);
    const got = { input: pass.input, head: pass.head, ...(pass.mtp.length ? { mtp: pass.mtp } : {}), ...Object.fromEntries(pass.stages.flat().map((k) => [k.part, k.steps])) };
    const { score, ...parts } = { input: 'ids emb', head: 'final_norm head probs', ...want[name] };
    for (const part of new Set([...Object.keys(got), ...Object.keys(parts)])) assert.equal(tidy((got[part] ?? []).map((s) => s.id).join(' ')), tidy(parts[part] ?? ''), `${name}: ${part}`);
    assert.equal(got.moe?.find((s) => s.id === 'score').fn, score, `${name}: router score`);
  }
});

test('operation graph: draws every step of the forward pass once, inputs above outputs', async () => {
  const { opGraph, groupsOf, GROUPS } = await import('../js/opgraph.js');
  const { forwardPass } = await import('../js/steps.js');
  for (const arch of graphArchs()) {
    const { arch: a } = compute(arch, sc());
    const { input, stages, head, mtp } = forwardPass(a);
    const lists = [['input', input], ...stages.flat().map((k) => [k.part, k.steps]), ['head', head], ['mtp', mtp]];
    const want = lists.flatMap(([part, steps]) => steps.map((s) => `${part}.${s.id}`)).sort();
    for (const open of [new Set(), new Set(GROUPS), ...GROUPS.map((g) => new Set([g]))]) for (const sym of [true, false]) {
      const { svg, drawn } = opGraph(a, { sym, open, kvTok: 1 });
      assert.deepEqual(drawn.map((s) => `${s.part}.${s.id}`).sort(), want, `${arch.name}, open: ${[...open]}`);
      const height = new Map(drawn.map((s) => [`${s.part}.${s.id}`, s.y]));
      for (const [part, steps] of lists) for (const s of steps) for (const from of s.from.filter((id) => id !== 'x')) {
        assert.ok(height.get(`${part}.${from}`) <= height.get(`${part}.${s.id}`), `${arch.name}: ${part}.${s.id} is drawn above its input ${from}`);
      }
      assert.ok(!/NaN|undefined|Infinity/.test(svg), `${arch.name}: bad number in the graph`);
      assert.ok(!svg.includes('<img'), 'model name is escaped');
      // Every group of this architecture has its button, and no other.
      const keys = [...svg.matchAll(/data-toggle="(\w+)" role="button"/g)].map((m) => m[1]).sort();
      assert.deepEqual(keys, groupsOf(a).sort(), arch.name);
    }
  }
});

test('norm position: OLMo 2 normalizes after attention and after the MLP', () => {
  const arch = fromHFConfig({ model_type: 'olmo2', vocab_size: 10, hidden_size: 8, num_hidden_layers: 2, num_attention_heads: 2, intermediate_size: 16 }).arch;
  assert.equal(arch.norm_pos, 'post');
  assert.equal(normalizeArch(preset('OLMo 2 7B')).norm_pos, 'post');
  assert.deepEqual(normSlots(arch), { preAttn: false, postAttn: true, preMlp: false, postMlp: true });
  assert.deepEqual(normSlots({ ...arch, N_norm: 4 }), { preAttn: true, postAttn: true, preMlp: true, postMlp: true });
  assert.deepEqual(normSlots({ N_norm: 2, norm_pos: 'pre' }), { preAttn: true, postAttn: false, preMlp: true, postMlp: false });
  assert.equal(row(compute(arch, sc()).props, 'norm_pos_p').text, 'after attention, after the MLP');
  assert.ok(archTags(arch)['Block × L'].some((x) => x.text === 'post-norm'));
});

test('steps without parameters: layers without RoPE, Gemma scaling and soft caps, post-norm families with QK-norm', async () => {
  const { opGraph, GROUPS } = await import('../js/opgraph.js');
  const { unsupportedReason } = await import('../js/model.js');
  const base = { vocab_size: 10, hidden_size: 16, num_hidden_layers: 8, num_attention_heads: 2, intermediate_size: 16 };
  const cfg = (over) => fromHFConfig({ ...base, ...over }).arch;
  const draw = (a, o = {}) => opGraph(effectiveArch(a).arch, { open: new Set(GROUPS), ...o }).svg;
  // SmolLM3: a 0 in no_rope_layers means no RoPE; by default every 4th layer.
  assert.equal(normalizeArch(preset('SmolLM3 3B')).L_norope, 9);
  assert.equal(cfg({ model_type: 'smollm3' }).L_norope, 2);
  assert.equal(cfg({ model_type: 'smollm3', no_rope_layers: [1, 1, 1, 0, 1, 1, 1, 1] }).L_norope, 1);
  assert.match(draw(preset('SmolLM3 3B')), /27 \/ 36/);
  // Gemma 2: embedding × √d, soft caps; the 27B models divide by √144 instead of √d_h.
  const g2 = cfg({ model_type: 'gemma2', head_dim: 8, query_pre_attn_scalar: 144 });
  assert.deepEqual([g2.scaling, g2.q_scale], ['caps', 144]);
  assert.equal((draw(g2).match(/>soft cap</g) ?? []).length, 2);
  assert.match(draw(g2, { sym: false }), /÷ √144/);
  const g3 = normalizeArch(preset('Gemma 3 1B'));
  assert.deepEqual([g3.scaling, g3.q_scale], ['emb', 0]);
  assert.match(draw(g3), /× √d</);
  assert.ok(!/soft cap</.test(draw(g3)));
  // Post-norm families also have QK-norm.
  for (const [mt, qk] of [['olmo2', 'full'], ['olmo3', 'full'], ['exaone4', 'per_head']]) {
    const { arch, warnings } = fromHFConfig({ ...base, model_type: mt });
    assert.deepEqual([arch.norm_pos, arch.qk_norm, warnings.length], ['post', qk, 0], mt);
  }
  // Gemma 4: per-layer embeddings and other changes, not supported.
  assert.ok(unsupportedReason('gemma4') && unsupportedReason('gemma4_text') && !unsupportedReason('gemma3_text'));
  // The router bias is drawn at the choice of experts, not on the router matrix.
  assert.match(draw(preset('DeepSeek-V3 671B')), /\+ b, top-k/);
  assert.equal(effectiveArch(normalizeArch({ ...preset('Qwen3 8B'), L_norope: 99, N_norm: 5 })).notes.length, 2);
});

test('families on the deny-list are rejected from a GGUF header too, supported ones are not', async () => {
  const { archFromGGUF } = await import('../js/gguf.js');
  const { unsupportedReason, UNSUPPORTED_GGUF } = await import('../js/model.js');
  for (const a of ['gemma4', 'gemma4-assistant', 'gemma3n', 'deepseek32', 'deepseek4', 'kimi-linear', 'kimi-k3', 'qwen3next', 'qwen35moe', 'falcon-h1', 'nemotron_h_moe', 'lfm3', 'rwkv7', 'arwkv7']) {
    assert.throws(() => archFromGGUF({ kv: { 'general.architecture': a }, tensors: [] }, a), /not model|not supported/, a);
  }
  for (const a of ['gemma', 'gemma2', 'gemma3', 'deepseek', 'deepseek2', 'qwen3', 'qwen3moe', 'lfm2', 'lfm2moe', 'falcon', 'nemotron', 'granite', 'llama', 'olmo2']) {
    assert.equal(unsupportedReason(a, UNSUPPORTED_GGUF), null, a);
  }
  // MLA models have no field for layers without RoPE.
  assert.equal(effectiveArch(normalizeArch({ ...preset('DeepSeek-V3 671B'), L_norope: 10 })).arch.L_norope, 0);
});

test('parallel blocks: import of every family matches the parameter count of its modeling code', async () => {
  const { forwardPass } = await import('../js/steps.js');
  // Totals from HF Transformers 5.20.2: the model built from its config on the meta device, parameters counted.
  // Each config holds only the keys that matter. [config, total, expected fields]
  const neox = { model_type: 'gpt_neox', hidden_act: 'gelu', tie_word_embeddings: false, rotary_pct: 0.25, max_position_embeddings: 2048 };
  const phi = { model_type: 'phi', hidden_act: 'gelu_new', tie_word_embeddings: false, vocab_size: 51200 };
  const falcon = { model_type: 'falcon', vocab_size: 65024, alibi: false, bias: false };
  const stable = { model_type: 'stablelm', vocab_size: 100352, tie_word_embeddings: false, partial_rotary_factor: 0.25 };
  const own = { parallel: true, N_norm: 2 };
  const one = { parallel: true, N_norm: 1 };
  const cases = {
    'pythia-160m': [{ ...neox, vocab_size: 50304, hidden_size: 768, num_hidden_layers: 12, num_attention_heads: 12, intermediate_size: 3072, use_parallel_residual: true }, 162322944, { ...own, rope_dim: 16 }],
    'gpt-neox-20b': [{ ...neox, vocab_size: 50432, hidden_size: 6144, num_hidden_layers: 44, num_attention_heads: 64, intermediate_size: 24576 }, 20554567680, { ...own, rope_dim: 24 }],
    'phi-1_5': [{ ...phi, hidden_size: 2048, num_hidden_layers: 24, num_attention_heads: 32, intermediate_size: 8192, partial_rotary_factor: 0.5 }, 1418270720, { ...one, rope_dim: 32, head_bias: true }],
    'falcon-7b': [{ ...falcon, hidden_size: 4544, num_hidden_layers: 32, num_attention_heads: 71, multi_query: true, parallel_attn: true }, 6921720704, { ...one, n_kv: 1, tie: true, rope_dim: 0 }],
    'falcon-40b': [{ ...falcon, hidden_size: 8192, num_hidden_layers: 60, num_attention_heads: 128, num_kv_heads: 8, new_decoder_architecture: true, parallel_attn: true }, 41303293952, { ...own, n_kv: 8 }],
    'falcon-11B': [{ ...falcon, hidden_size: 4096, num_hidden_layers: 60, num_attention_heads: 32, num_kv_heads: 8, ffn_hidden_size: 16384, multi_query: true, new_decoder_architecture: true, num_ln_in_parallel_attn: 1, parallel_attn: true, tie_word_embeddings: false }, 11102822400, { ...one, n_kv: 8 }],
    'falcon-rw-1b': [{ ...falcon, vocab_size: 50304, hidden_size: 2048, num_hidden_layers: 24, num_attention_heads: 32, multi_query: false, parallel_attn: false, bias: true, alibi: true }, 1311625216, { parallel: false, N_norm: 2, n_kv: 32 }],
    'codegen-350M': [{ model_type: 'codegen', vocab_size: 51200, n_embd: 1024, n_layer: 20, n_head: 16, rotary_dim: 32, tie_word_embeddings: false }, 356712448, { ...one, rope_dim: 32, head_bias: true, qkv_bias: false }],
    'gpt-j-6b': [{ model_type: 'gptj', vocab_size: 50400, n_embd: 4096, n_layer: 28, n_head: 16, rotary_dim: 64, tie_word_embeddings: false }, 6050882784, { ...one, rope_dim: 64, head_bias: true }],
    'stablelm-2-1_6b': [{ ...stable, hidden_size: 2048, num_hidden_layers: 24, num_attention_heads: 32, num_key_value_heads: 32, intermediate_size: 5632, use_qkv_bias: true }, 1644515328, { parallel: false, N_norm: 2, rope_dim: 16 }],
    'stablelm-2-12b': [{ ...stable, hidden_size: 5120, num_hidden_layers: 40, num_attention_heads: 32, num_key_value_heads: 8, intermediate_size: 13824, use_qkv_bias: false, use_parallel_residual: true, qk_layernorm: true }, 12143185920, { ...one, qk_norm: 'full', rope_dim: 40 }],
  };
  for (const [name, [config, total, want]] of Object.entries(cases)) {
    const { arch, warnings } = fromHFConfig(config, name);
    assert.equal(compute(arch, sc()).totals.params, total, name);
    assert.deepEqual(Object.fromEntries(Object.keys(want).map((k) => [k, arch[k]])), want, name);
    assert.ok(!warnings.some((w) => /Unknown family|not set/.test(String(w))), `${name}: ${warnings}`);
  }
  assert.equal(fromHFConfig({ ...cases['gpt-neox-20b'][0], use_parallel_residual: false }).arch.parallel, false);
  // Command R7B: RoPE in the sliding-window layers only, every 4th layer has neither.
  const r7 = fromHFConfig({ model_type: 'cohere2', vocab_size: 10, hidden_size: 8, num_hidden_layers: 8, num_attention_heads: 2, intermediate_size: 16, sliding_window: 4, max_position_embeddings: 64 }).arch;
  assert.deepEqual([r7.parallel, r7.L_swa, r7.L_norope, r7.scaling, r7.norm], [true, 6, 2, 'logits', 'layernorm_w']);
  // The MLP never reads what attention wrote: its first matrix reads the shared norm, its own norm, or the stream.
  const reads = (over) => { const { steps } = forwardPass(effectiveArch(normalizeArch({ ...preset('Qwen3 8B'), parallel: true, ...over })).arch).stages[0][0]; const at = (id) => steps.find((s) => s.id === id)?.from; return [at('q'), at('up'), at('pre_mlp'), at('add'), at('add_mlp')].map(String); };
  assert.deepEqual(reads({ N_norm: 1 }), ['pre', 'pre', 'undefined', 'x,o', 'add,down']);
  assert.deepEqual(reads({ N_norm: 2 }), ['pre', 'pre_mlp', 'x', 'x,o', 'add,down']);
  assert.deepEqual(reads({ N_norm: 2, norm_pos: 'post' }), ['x', 'x', 'undefined', 'x,post', 'add,post_mlp']);
  // Layers of two kinds cannot be drawn in parallel: said in a note, the counts stay.
  const mixed = { ...preset('LFM2 1.2B'), parallel: true };
  const { arch: seq, notes } = effectiveArch(normalizeArch(mixed));
  assert.ok(!seq.parallel && notes.some((n) => /drawn one after the other/.test(String(n))));
  assert.equal(compute(normalizeArch(mixed), sc()).totals.params, 1170340608);
  assert.ok(archTags(preset('Phi-2 2.7B'))['Block × L'].some((x) => x.text === 'parallel'));
});

// The connections of a drawn graph, read back from the picture: the boxes every wire leaves and reaches.
// Wires that meet (an end of one lies on the other) are one net; wires that only cross are not.
const nodeOf = (s) => `${s.part}.${s.group ?? s.id}`; // a closed group is one box
function connections(svg, drawn) {
  const boxes = [...new Map(drawn.filter((s) => s.box).map((s) => [nodeOf(s), { id: nodeOf(s), box: s.box }])).values()];
  const inside = ([x, y], { box: [l, t, r, b] }, tol) => x >= l - tol && x <= r + tol && y >= t - tol && y <= b + tol;
  let wires = []; // straight pieces, in the direction they are drawn; first / last: an end of the whole wire
  for (const [, d] of svg.matchAll(/<path d="([^"]+)" class="o-(?:w|stream)"/g)) {
    for (const line of d.split('M').filter(Boolean)) {
      const pts = [];
      for (const [, op, n, m] of `M${line}`.matchAll(/([MLVH])\s*(-?[\d.]+)(?:\s+(-?[\d.]+))?/g)) {
        const at = pts.at(-1);
        pts.push(op === 'V' ? [at[0], +n] : op === 'H' ? [+n, at[1]] : [+n, +m]);
      }
      pts.slice(1).forEach((q, i) => wires.push({ p: pts[i], q, first: i === 0, last: i === pts.length - 2 }));
    }
  }
  // The residual stream runs through its + signs: each ends one net and starts the next.
  for (const { box: [l, t, r, b] } of boxes) {
    wires = wires.flatMap((w) => (w.p[0] === w.q[0] && w.p[0] > l && w.p[0] < r && w.p[1] < t && w.q[1] > b
      ? [{ ...w, q: [w.p[0], t], last: true }, { ...w, p: [w.p[0], b], first: true }] : [w]));
  }
  const on = ([x, y], { p, q }) => x >= Math.min(p[0], q[0]) - 0.5 && x <= Math.max(p[0], q[0]) + 0.5 && y >= Math.min(p[1], q[1]) - 0.5 && y <= Math.max(p[1], q[1]) + 0.5;
  // Across the border of a group a wire is drawn in two parts, a few pixels apart.
  const meets = (v, w) => v.last && w.first && v.q[0] === w.p[0] && Math.abs(v.q[1] - w.p[1]) <= 4;
  const net = wires.map((_, i) => i);
  const find = (i) => (net[i] === i ? i : (net[i] = find(net[i])));
  wires.forEach((v, i) => wires.forEach((w, j) => { if (i !== j && (on(v.p, w) || on(v.q, w) || meets(v, w))) net[find(i)] = find(j); }));
  const nets = new Map();
  wires.forEach((w, i) => {
    const n = nets.get(find(i)) ?? { from: new Set(), to: new Set() };
    nets.set(find(i), n);
    for (const b of boxes) {
      if (w.first && inside(w.p, b, 3)) n.from.add(b.id);
      if (w.last && inside(w.q, b, 3)) n.to.add(b.id);
    }
  });
  return [...new Set([...nets.values()].flatMap((n) => [...n.to].flatMap((to) => [...n.from].map((from) => `${from} > ${to}`))))].sort();
}

test('operation graph: the wires of the picture connect what the steps say', async () => {
  const { opGraph, groupsOf } = await import('../js/opgraph.js');
  const { forwardPass } = await import('../js/steps.js');
  for (const arch of graphArchs()) {
    const { arch: a } = compute(arch, sc());
    const { input, stages, head, mtp } = forwardPass(a);
    const groups = groupsOf(a);
    for (const open of [groups, [], ...groups.map((g) => groups.filter((x) => x !== g))]) {
      const { svg, drawn } = opGraph(a, { open: new Set(open) });
      const boxed = new Map(drawn.filter((s) => s.box).map((s) => [`${s.part}.${s.id}`, nodeOf(s)]));
      const want = new Set();
      let x = `input.${input.at(-1).id}`; // what the stream holds: the embedding, then the last + drawn on it
      for (const [part, steps] of [['input', input], ...stages.flat().map((k) => [k.part, k.steps]), ['head', head], ['mtp', mtp]]) {
        const byId = new Map(steps.map((s) => [s.id, s]));
        // A step that is only a label on a wire (one head, a slice) passes on what it reads.
        const sources = (id) => (id === 'x' ? (part === 'mtp' ? [] : [x]) : boxed.has(`${part}.${id}`) ? [boxed.get(`${part}.${id}`)] : byId.get(id).from.flatMap(sources));
        for (const s of steps) if (boxed.has(`${part}.${s.id}`)) for (const from of s.from.flatMap(sources)) {
          const to = boxed.get(`${part}.${s.id}`);
          if (from !== to) want.add(`${from} > ${to}`);
        }
        if (stages.flat().some((k) => k.steps === steps)) x = `${part}.${steps.at(-1).id}`;
      }
      assert.deepEqual(connections(svg, drawn), [...want].sort(), `${arch.name}, open: ${open}`);
      assert.equal(/>same input /.test(svg), a.parallel, `${arch.name}: label of the rail`);
    }
  }
});

test('forward pass as data: what every step reads, as in the reference modeling code', async () => {
  const { forwardPass } = await import('../js/steps.js');
  // Written by hand, like the order of operations above. step<inputs
  const heads = 'scores<q_h+k_h scale<scores mask<scale softmax<mask mix<softmax+v_h';
  const split = 'q_h<q_rope k_h<k_cache v_h<v_cache';
  const gqa = 'concat_g<mix concat<concat_g o<concat';
  const rope = 'q_rope<q k_rope<k k_cache<k_rope v_cache<v';
  const qkv = (x) => `q<${x} k<${x} v<${x}`;
  const glu = (x) => `gate<${x} up<${x} act<gate glu<act+up down<glu`;
  const experts = `pre<x router<pre score<router topk<score ${glu('pre')} sum<topk+down`;
  const want = {
    'GPT-2 124M': { input: 'ids< emb<ids pos_ids< pos<pos_ids emb_pos<emb+pos', attention: `pre<x ${qkv('pre')} k_cache<k v_cache<v q_h<q k_h<k_cache v_h<v_cache ${heads} concat<mix o<concat add<x+o`, dense: 'pre<x up<pre act<up down<act add<x+down' },
    'Llama 3.1 8B': { attention: `pre<x ${qkv('pre')} ${rope} ${split} ${heads} ${gqa} add<x+o`, dense: `pre<x ${glu('pre')} add<x+down`, head: 'final_norm<x head<final_norm probs<head' },
    'Qwen3 8B': { attention: `pre<x ${qkv('pre')} q_norm<q k_norm<k q_rope<q_norm k_rope<k_norm k_cache<k_rope v_cache<v ${split} ${heads} ${gqa} add<x+o` },
    'OLMo 2 7B': { attention: `${qkv('x')} q_norm<q k_norm<k q_rope<q_norm k_rope<k_norm k_cache<k_rope v_cache<v ${split} ${heads} concat<mix o<concat post<o add<x+post`, dense: `${glu('x')} post<down add<x+post` },
    'Gemma 2 9B': { attention: `pre<x ${qkv('pre')} ${rope} ${split} ${heads.replace('mask<scale', 'cap<scale mask<cap')} ${gqa} post<o add<x+post`, head: 'final_norm<x head<final_norm logit_cap<head probs<logit_cap' },
    'Mixtral 8x7B': { moe: `${experts} add<x+sum` },
    'LFM2 8B-A1B': { conv: 'pre<x in<pre B<in C<in X<in bx<B+X state<bx conv<state cbx<conv+C out<cbx add<x+out', moe: `${experts} add<x+sum` },
    'DeepSeek-V3 671B': {
      mla: `pre<x q_a<pre q_norm<q_a q<q_norm q_rope<q kv_a<pre k_r<kv_a latent<kv_a k_rope<k_r kv_norm<latent k_cache<k_rope v_cache<kv_norm kv_b<v_cache k_n<kv_b v<kv_b k<k_n+k_cache q_h<q_rope k_h<k v_h<v ${heads} concat<mix o<concat add<x+o`,
      moe: `${experts} shared<pre plus<sum+shared add<x+plus`,
      mtp: 'next_ids< emb<next_ids x_norm<x emb_norm<emb join<x_norm+emb_norm proj<join block<proj norm<block head<norm',
    },
    'Pythia 6.9B': { parallel: `pre<x ${qkv('pre')} ${rope} ${split} ${heads} concat<mix o<concat pre_mlp<x up<pre_mlp act<up down<act add<x+o add_mlp<add+down` },
    'Phi-2 2.7B': { parallel: `pre<x ${qkv('pre')} ${rope} ${split} ${heads} concat<mix o<concat up<pre act<up down<act add<x+o add_mlp<add+down` },
    'Command R 35B': { parallel: `pre<x ${qkv('pre')} ${rope} ${split} ${heads} ${gqa} ${glu('pre')} add<x+o add_mlp<add+down`, head: 'final_norm<x head<final_norm logit_scale<head probs<logit_scale' },
  };
  for (const [name, parts] of Object.entries(want)) {
    const pass = forwardPass(compute(normalizeArch(preset(name)), sc()).arch);
    const got = { input: pass.input, head: pass.head, mtp: pass.mtp, ...Object.fromEntries(pass.stages.flat().map((k) => [k.part, k.steps])) };
    for (const [part, text] of Object.entries(parts)) assert.deepEqual(got[part].map((s) => `${s.id}<${s.from.join('+')}`).sort(), text.split(' ').sort(), `${name}: ${part}`);
  }
});

test('GGUF: parallel families by name and tensors, a warning for families that were not checked', async () => {
  const { archFromGGUF } = await import('../js/gguf.js');
  const [d, V, ff] = [16, 32, 64];
  // A small header: `norms` are block norms, `bias` puts a bias on every norm.
  const load = (a, { norms, bias = true, fused = false, n_kv = 4, gated = false, qk = false, out = [], kv = {}, L = 8 }) => {
    const tensors = [['token_embd.weight', [d, V]], ['output_norm.weight', [d]], ...(bias ? [['output_norm.bias', [d]]] : []), ...out];
    for (let l = 0; l < L; l++) {
      const b = `blk.${l}`;
      for (const n of norms) tensors.push([`${b}.${n}.weight`, [d]], ...(bias ? [[`${b}.${n}.bias`, [d]]] : []));
      if (fused) tensors.push([`${b}.attn_qkv.weight`, [d, (4 + 2 * n_kv) * 4]]);
      else tensors.push([`${b}.attn_q.weight`, [d, d]], [`${b}.attn_k.weight`, [d, 4 * n_kv]], [`${b}.attn_v.weight`, [d, 4 * n_kv]]);
      if (qk) tensors.push([`${b}.attn_q_norm.weight`, [4, 4]], [`${b}.attn_k_norm.weight`, [4, n_kv]]);
      tensors.push([`${b}.attn_output.weight`, [d, d]], [`${b}.ffn_up.weight`, [d, ff]], [`${b}.ffn_down.weight`, [kv.feed_forward_length ?? ff, d]], ...(gated ? [[`${b}.ffn_gate.weight`, [d, ff]]] : []));
    }
    const meta = { block_count: L, embedding_length: d, 'attention.head_count': 4, 'attention.head_count_kv': n_kv, feed_forward_length: ff, ...kv };
    const m = archFromGGUF({ kv: { 'general.architecture': a, ...Object.fromEntries(Object.entries(meta).map(([k, v]) => [`${a}.${k}`, v])) }, tensors: tensors.map(([name, shape]) => ({ name, shape })) }, a);
    assert.equal(compute(m.arch, sc()).totals.params, m.params, `${a}: count`);
    assert.deepEqual(m.extra, [], `${a}: every tensor is known`);
    return { ...m, said: m.warnings.map(String).join(' ') };
  };
  const is = ({ arch, said }, want, warns = null) => {
    assert.deepEqual(Object.fromEntries(Object.keys(want).map((k) => [k, arch[k]])), want, arch.name);
    if (warns) assert.match(said, warns); else assert.equal(said, '', arch.name);
  };
  const head = [['output.weight', [d, V]]];
  is(load('falcon', { norms: ['attn_norm'], fused: true, n_kv: 1 }), { parallel: true, N_norm: 1, norm: 'layernorm', n_kv: 1, act: 'gelu', mlp: 'standard' });
  is(load('falcon', { norms: ['attn_norm', 'attn_norm_2'], fused: true, n_kv: 2 }), { parallel: true, N_norm: 2 });
  is(load('phi2', { norms: ['attn_norm'], out: [...head, ['output.bias', [V]]], kv: { 'rope.dimension_count': 2 } }), { parallel: true, N_norm: 1, head_bias: true, tie: false, rope_dim: 2 });
  const neox = { norms: ['attn_norm', 'ffn_norm'], fused: true, out: head };
  is(load('gptneox', { ...neox, kv: { use_parallel_residual: true, 'rope.dimension_count': 1 } }), { parallel: true, N_norm: 2, rope_dim: 1, head_bias: false });
  is(load('gptneox', { ...neox, kv: { use_parallel_residual: false } }), { parallel: false, N_norm: 2 });
  const cohere = { norms: ['attn_norm'], bias: false, gated: true, n_kv: 2 };
  is(load('command-r', cohere), { parallel: true, N_norm: 1, norm: 'layernorm_w', scaling: 'logits', L_norope: 0, tie: true, qk_norm: 'none' });
  is(load('command-r', { ...cohere, qk: true }), { parallel: true, qk_norm: 'full' }, /every head has a LayerNorm/);
  is(load('cohere2', cohere), { parallel: true, norm: 'layernorm_w', scaling: 'logits', L_norope: 2 });
  is(load('stablelm', { norms: ['attn_norm'], gated: true, qk: true, out: head }), { parallel: true, N_norm: 1, qk_norm: 'full' }, /every head has a LayerNorm/);
  is(load('stablelm', { norms: ['attn_norm', 'ffn_norm'], gated: true, out: head }), { parallel: false, N_norm: 2, norm: 'layernorm' });
  // Sequential and checked: nothing to say. Not checked: the count is right, but the order is a guess.
  is(load('llama', { norms: ['attn_norm', 'ffn_norm'], bias: false, gated: true }), { parallel: false, norm: 'rmsnorm' });
  is(load('granite', { norms: ['attn_norm', 'ffn_norm'], bias: false, gated: true }), { parallel: false }, /Granite multiplies/);
  // EXAONE 4: the 64-layer model has no RoPE in every 4th layer, the small one has it everywhere.
  is(load('exaone4', { norms: ['post_attention_norm', 'post_ffw_norm'], bias: false, gated: true }), { L_norope: 0 });
  is(load('exaone4', { norms: ['post_attention_norm', 'post_ffw_norm'], bias: false, gated: true, kv: { block_count: 64 }, L: 64 }), { L_norope: 16 });
  // Phi-3 and Phi-4: gate and up in one tensor.
  is(load('phi3', { norms: ['attn_norm', 'ffn_norm'], bias: false, kv: { feed_forward_length: ff / 2 } }), { mlp: 'gated', ff: ff / 2, parallel: false });
  is(load('newfamily', { norms: ['attn_norm', 'ffn_norm'], bias: false, gated: true }), { parallel: false }, /^Unknown GGUF family "newfamily"[^]*still wrong\.$/);
  is(load('plamo', { norms: ['attn_norm'], bias: false, gated: true, out: head }), { parallel: false, N_norm: 1 }, /Unknown GGUF family "plamo"[^]*One norm per layer/);
});

test('parallel families: defaults of missing keys, older names, notes in the overview', async () => {
  const { archDiagram } = await import('../js/viz.js');
  const base = { vocab_size: 100, num_hidden_layers: 8, hidden_size: 1024, num_attention_heads: 8, intermediate_size: 300, tie_word_embeddings: false };
  const arch = (c) => fromHFConfig({ ...base, ...c }).arch;
  const old = { vocab_size: 100, n_embd: 1024, n_layer: 8, n_head: 8 };
  // The class defaults of HF Transformers.
  assert.equal(fromHFConfig({ model_type: 'gptj', ...old }).arch.rope_dim, 64);
  assert.equal(fromHFConfig({ model_type: 'codegen', ...old, rotary_dim: 32 }).arch.rope_dim, 32);
  assert.deepEqual([arch({ model_type: 'stablelm' }).n_kv, arch({ model_type: 'stablelm' }).rope_dim, arch({ model_type: 'phi' }).rope_dim], [32, 32, 64]);
  assert.equal(arch({ model_type: 'gpt_neox' }).rope_dim, 32);
  // Transformers 5 moves the share of the head into rope_parameters.
  for (const model_type of ['gpt_neox', 'phi', 'stablelm']) assert.equal(arch({ model_type, rope_parameters: { partial_rotary_factor: 0.75 } }).rope_dim, 96, model_type);
  // Falcon, GPT-J and CodeGen do not read intermediate_size.
  for (const model_type of ['falcon', 'gptj', 'codegen']) assert.equal(arch({ model_type }).ff, 4096, model_type);
  const bare = arch({ model_type: 'gpt_neox', attention_bias: false });
  assert.deepEqual([bare.qkv_bias, bare.o_bias, bare.mlp_bias], [false, false, true]);
  const cohere = fromHFConfig({ ...base, model_type: 'cohere', use_qk_norm: true });
  assert.equal(cohere.arch.qk_norm, 'full');
  assert.ok(cohere.warnings.some((w) => /every head has a LayerNorm/.test(String(w))));
  // Falcon under the names it had before it joined Transformers: totals of the 7B and the 40B.
  const rw = { vocab_size: 65024, alibi: false, bias: false, parallel_attn: true };
  const total = (c) => { const { arch: a, warnings } = fromHFConfig({ ...rw, ...c }); assert.deepEqual(warnings.map(String).filter((w) => /Unknown/.test(w)), []); return [a.N_norm, a.n_kv, compute(a, sc()).totals.params]; };
  assert.deepEqual(total({ model_type: 'RefinedWebModel', hidden_size: 4544, n_layer: 32, n_head: 71, multi_query: true }), [1, 1, 6921720704]);
  assert.deepEqual(total({ model_type: 'RefinedWeb', hidden_size: 8192, n_layer: 60, n_head: 128, n_head_kv: 8 }), [2, 8, 41303293952]);
  const says = (name) => ['in parallel, on the same input', '(shared by attention and MLP)', 'with a bias'].map((s) => archDiagram(preset(name)).includes(s));
  assert.deepEqual(says('Phi-2 2.7B'), [true, true, true]);
  assert.deepEqual(says('Pythia 6.9B'), [true, false, false]);
  assert.deepEqual(says('Llama 3.1 8B'), [false, false, false]);
});

test('operation graph: every symbol and lane carries its own name', async () => {
  const { opGraph, GROUPS } = await import('../js/opgraph.js');
  const same = { scores: '×', mix: '×', glu: '⊙', bx: '⊙', cbx: '⊙', join: '‖', sum: 'Σ', plus: '+', add: '+', add_mlp: '+', emb_pos: '+', softmax: 'softmax', probs: 'softmax', mask: '+ causal mask', cap: 'soft cap', logit_cap: 'soft cap', logit_scale: '× logit_scale' };
  const starts = { q_norm: /^norm( per head)?$/, k_norm: /^norm( per head)?$/, q_h: 'Q_h', k_h: 'K', v_h: 'V', B: 'B', C: 'C', X: 'X', scale: '÷', act: /^(SiLU|GELU|ReLU)$/, score: /^(softmax|sigmoid)$/, topk: /top-k$/, q_rope: 'RoPE', k_rope: 'RoPE', pre: /Norm$/, post: /Norm$/, pre_mlp: /Norm$/, post_mlp: /Norm$/, final_norm: /^Final .*Norm$/, emb_scale: '× √d' };
  const seen = new Set();
  for (const arch of graphArchs()) {
    const { arch: a } = compute(arch, sc());
    const { svg, drawn } = opGraph(a, { open: new Set(GROUPS) });
    for (const { part, id, label } of drawn) {
      const where = `${arch.name}: ${part}.${id} says ${label}`;
      if (a.attn === 'mla' && /^(q|kv)_norm$/.test(id)) assert.equal(label, 'RMSNorm', where);
      else if (a.attn === 'mla' && id === 'k') assert.equal(label, '‖', where);
      else if (id in same) assert.equal(label, same[id], where);
      else if (starts[id] instanceof RegExp) assert.match(label, starts[id], where);
      else if (id in starts) assert.ok(label.startsWith(starts[id]), where);
      else continue;
      seen.add(id);
    }
    assert.equal(svg.includes('>expert ids<') && svg.includes('class="o-w o-dash"'), drawn.some((s) => s.part === 'moe' || s.id === 'topk'), `${arch.name}: which experts run`);
  }
  assert.deepEqual([...Object.keys(same), ...Object.keys(starts)].filter((id) => !seen.has(id)), [], 'every rule was used');
});

test('families with an exact count that still differ: EXAONE 4 without RoPE in some layers, notes for OLMo, Qwen2-MoE and YaRN', async () => {
  const { archFromGGUF } = await import('../js/gguf.js');
  const base = { vocab_size: 100, hidden_size: 64, num_hidden_layers: 8, num_attention_heads: 4, intermediate_size: 128, max_position_embeddings: 4096 };
  const layer_types = Array.from({ length: 8 }, (_, i) => ((i + 1) % 4 ? 'sliding_attention' : 'full_attention'));
  const exa = (c) => { const { arch: a } = fromHFConfig({ ...base, model_type: 'exaone4', ...c }); return [a.L_swa, a.L_norope]; };
  assert.deepEqual(exa({ sliding_window: 1024, layer_types }), [6, 2]);
  assert.deepEqual(exa({ sliding_window: 1024, sliding_window_pattern: 'LLLG' }), [6, 2]);
  assert.deepEqual(exa({ sliding_window: null, layer_types: layer_types.map(() => 'full_attention') }), [0, 0]);
  const said = (c) => fromHFConfig({ ...base, ...c }).warnings.map(String).join(' ');
  assert.match(said({ model_type: 'olmo' }), /first OLMo have no weights/);
  assert.match(said({ model_type: 'qwen2_moe', num_experts: 4, num_experts_per_tok: 2, moe_intermediate_size: 32, shared_expert_intermediate_size: 32 }), /sigmoid gate on the shared expert/);
  const gguf = (a, kv, extra = []) => archFromGGUF({ kv: { 'general.architecture': a, [`${a}.block_count`]: 1, [`${a}.attention.head_count`]: 2, ...kv },
    tensors: [['token_embd.weight', [8, 16]], ...extra].map(([name, shape]) => ({ name, shape })) }, a).warnings.map(String).join(' ');
  const mla = [['blk.0.attn_kv_a_mqa.weight', [8, 6]]];
  const ds = { 'deepseek2.attention.kv_lora_rank': 4, 'deepseek2.attention.key_length': 6, 'deepseek2.attention.value_length': 4, 'deepseek2.rope.dimension_count': 2 };
  assert.match(gguf('deepseek2', { ...ds, 'deepseek2.rope.scaling.yarn_log_multiplier': 0.0707 }, mla), /YaRN also multiplies/);
  assert.doesNotMatch(gguf('deepseek2', ds, mla), /YaRN/);
  assert.match(gguf('olmo', {}), /Unknown GGUF family "olmo"[^]*first OLMo have no weights/);
  assert.match(gguf('qwen2moe', {}, [['blk.0.ffn_gate_inp_shexp.weight', [8, 1]]]), /sigmoid gate on the shared expert/);
});
