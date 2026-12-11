// Run: node --test tests/
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { evaluate, substitute, fmtNum } from '../js/expr.js';
import { fromHFConfig, normalizeArch, effectiveArch, explainHFCount, unsupportedReason } from '../js/model.js';
import { compute, DEFAULT_SCENARIO } from '../js/engine.js';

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
  assert.throws(() => fromHFConfig({ model_type: 'deepseek_v3', hidden_size: 1, num_hidden_layers: 1, num_attention_heads: 1, vocab_size: 1, kv_lora_rank: 512 }), /MLA/);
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
  assert.equal(out[1].unsupported, true);
});

test('model list: text LLMs only, most downloaded first, cut to top N', async () => {
  const { filterOwnerModels, selectModels } = await import('../js/hub.js');
  const m = (id, pipeline_tag, downloads) => ({ id, pipeline_tag, downloads, tags: ['safetensors'] });
  const models = filterOwnerModels([
    m('Qwen/Qwen3-8B', 'text-generation', 500), m('Qwen/Qwen3-0.6B', 'text-generation', 900),
    m('Qwen/Qwen3-TTS-1.7B', 'text-generation', 9999), m('Qwen/Qwen2.5-VL-7B-Instruct', 'image-text-to-text', 800),
    m('Qwen/Qwen3-32B', 'text-generation', 100),
  ]);
  const llm = selectModels(models, { llmOnly: true, top: 2 });
  assert.equal(llm.matching, 3);
  assert.deepEqual(llm.shown.map((x) => x.name), ['Qwen3-0.6B', 'Qwen3-8B']);
  assert.equal(selectModels(models, { llmOnly: false, top: 0 }).shown.length, 5);
  // The most downloaded are kept, then shown in natural name order.
  assert.deepEqual(selectModels(models, { llmOnly: true, top: 0 }).shown.map((x) => x.name), ['Qwen3-0.6B', 'Qwen3-8B', 'Qwen3-32B']);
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
  assert.deepEqual(archFromGGUF(parseGGUF(fused(8 * dh)), 'ok').warnings, []);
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
  for (const mt of ['deepseek_v3', 'deepseek_v4', 'qwen3_next', 'qwen3_5_text', 'nemotron_h', 'lfm2']) assert.ok(unsupportedReason(mt), mt);
  for (const mt of ['llama', 'qwen2', 'qwen3', 'qwen3_moe', 'gemma3_text', 'gpt_oss', 'glm4_moe']) assert.equal(unsupportedReason(mt), null, mt);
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
      normalizeArch({ ...base, E: 4, k: 9, L_moe: 999, n_kv: 99, L_swa: 999, W: 0, d: 0 })];
    for (const a of archs) for (const method of Object.keys(METHODS)) for (const prec of Object.keys(PRECISIONS)) for (const opt of Object.keys(OPTIMIZERS)) {
      const r = compute(a, sc({ method, prec, opt, attn: 'eager', loss: 'standard', ckpt: false, dq: false }), { hf_params: 1, count_src: 'gguf', modified: true });
      r.notes.map(String);
      archDiagram(r.arch);
    }
    for (const f of FIELDS) [f.label, f.group, ...(f.options ?? []).map((o) => o[1])].forEach((k) => t(k));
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
