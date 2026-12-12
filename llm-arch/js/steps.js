// The forward pass as data: every operation of a model in order, what it reads, the shape it returns and
// the parameters it holds. The operation graph (opgraph.js) draws these steps; tests check that shapes fit
// from step to step, that parameters add up to the engine's rows, and that the order is the right one.
//
// forwardPass(arch) returns { input, stages, head, mtp }, each a list of steps. A block is a list of stages
// (token mixing, then the MLP); a stage has one or more kinds of layer, when layers alternate. A kind names
// the part that draws it and its share of the L layers, and its steps start from the stream `x`, [s, d].
// When attention and MLP run in parallel, the block is one stage whose steps hold both.
//
// A step: { id, op, from: [ids], out: shape, params, w, group }. A shape is a list of 's' (tokens) and
// dimensions { s: symbol, v: value }. `copies`: how many times it runs side by side (heads, experts).
// To support a new architecture, follow "Adding an architecture" in AGENTS.md.

import { normSlots, normVecs } from './engine.js';

export const dim = (s, v) => ({ s, v });

const val = (x) => (typeof x === 'string' ? x : x.v);
const eq = (a, b) => a === b || (typeof a === 'number' && typeof b === 'number' && Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b)));
const same = (a, b) => a.length === b.length && a.every((x, i) => eq(val(x), val(b[i])));
const last = (shape) => val(shape.at(-1));
const total = (xs) => xs.reduce((a, b) => a + b, 0);

// Every kind of connection, with the rule its shapes must follow: (inputs, step) => true when they fit.
export const OPS = {
  input: (i) => i.length === 0,
  lookup: ([x], s) => x.length === 1 && eq(last(s.out), s.w.cols.v), // an id picks a row of a matrix
  linear: ([x], s) => eq(last(x), s.w.rows.v) && eq(last(s.out), s.w.cols.v), // x · W
  norm: ([x], s) => same(x, s.out) && Number.isInteger(Math.round(1e6 * last(x) / s.w.size.v) / 1e6), // whole, or per head
  map: (i, s) => i.length === 1 && same(i[0], s.out), // element by element, or along a row: RoPE, softmax, mask
  keep: (i, s) => i.length === 1 && same(i[0], s.out), // memory kept between tokens: KV cache, conv state
  conv: ([x], s) => same(x, s.out) && eq(last(x), s.w.rows.v), // depthwise: one kernel per channel
  add: (i, s) => i.length > 1 && i.every((x) => same(x, s.out)),
  mul: (i, s) => i.length > 1 && i.every((x) => same(x, s.out)), // element-wise product
  part: ([x], s) => last(s.out) <= last(x), // a slice; all slices of one source must add up to it
  heads: ([x], s) => eq(last(s.out) * s.copies, last(x)), // split into equal heads
  concat: (i, s) => eq(total(i.map((x, n) => last(x) * (s.times?.[n] ?? 1))), last(s.out)),
  scores: ([q, k], s) => same(q, k) && same(s.out, ['s', 's']), // Q · Kᵀ
  mix: ([w, v], s) => same(w, ['s', 's']) && same(v, s.out), // weighted sum of the values
  topk: ([x], s) => last(s.out) <= last(x),
  gather: ([w, e], s) => w.length === 2 && same(e, s.out), // sum of the chosen experts
  block: ([x], s) => same(x, s.out), // a part drawn as one box: shared experts, the block inside MTP
};

// Problems in a list of steps, as text; empty when every input exists and every shape fits.
export function checkSteps(steps, known = {}) {
  const errors = [];
  const out = new Map(Object.entries(known));
  const slices = new Map();
  for (const s of steps) {
    const missing = s.from.filter((id) => !out.has(id));
    if (out.has(s.id)) errors.push(`${s.id}: used twice`);
    else if (!OPS[s.op]) errors.push(`${s.id}: unknown operation ${s.op}`);
    else if (missing.length) errors.push(`${s.id}: reads ${missing} before it exists`);
    else if (!OPS[s.op](s.from.map((id) => out.get(id)), s)) errors.push(`${s.id}: ${s.op} of ${s.from.map((id) => JSON.stringify(out.get(id)))} does not give ${JSON.stringify(s.out)}`);
    if (s.op === 'part') slices.set(s.from[0], [...(slices.get(s.from[0]) ?? []), last(s.out)]);
    out.set(s.id, s.out);
  }
  for (const [id, parts] of slices) if (!eq(total(parts), last(out.get(id)))) errors.push(`${id}: its parts add up to ${total(parts)}`);
  // Nothing is computed for nothing: every step but the last one is read.
  const read = new Set(steps.flatMap((s) => s.from));
  for (const s of steps.slice(0, -1)) if (!read.has(s.id)) errors.push(`${s.id}: never read`);
  return errors;
}

export function forwardPass(a) {
  const d = dim('d', a.d);
  const V = dim('V', a.V);
  const E = dim('E', a.E);
  const X = ['s', d];
  const SS = ['s', 's'];
  const at = normSlots(a);
  const gated = a.mlp === 'gated';

  // A list under construction. Each method adds a step and returns its id, so a chain reads in order.
  // `slot` is the component (and its color) that owns the parameters.
  const build = (slot) => {
    const steps = [];
    let group;
    const add = (id, op, from, out, more = {}) => { steps.push({ id, op, from: [].concat(from), out, params: 0, group, ...more }); return id; };
    const matrix = (op) => (id, from, name, rows, cols, { bias = false, copies = 1, tied = false, out = ['s', cols], as = slot } = {}) =>
      add(id, op, from, out, { copies, w: { name, rows, cols, slot: as, bias, tied }, params: copies * ((tied ? 0 : rows.v * cols.v) + (bias ? cols.v : 0)) });
    return {
      steps, add,
      in: (key, fn, as = slot) => { const before = [group, slot]; [group, slot] = [key, as]; const r = fn(); [group, slot] = before; return r; },
      linear: matrix('linear'), lookup: matrix('lookup'), conv: matrix('conv'),
      // Norms inside attention (QK-norm, MLA latents) have a weight only, as the engine counts them.
      norm: (id, from, shape, { size = shape.at(-1), as = 'norm' } = {}) => {
        const [type, vecs] = as === 'attn' ? ['rmsnorm', 1] : [a.norm, normVecs(a)];
        return add(id, 'norm', from, shape, { w: { size, slot: as, type, vecs }, params: vecs * size.v });
      },
    };
  };

  // ---------- parts of a layer: what happens between the stream and the residual add ----------

  // Scores, softmax and the weighted sum in every head, then concat and the output projection.
  const core = (b, { q, k, v, dq, dv, kvHeads }) => {
    const perGroup = kvHeads !== 1 && kvHeads !== a.n_q ? dim('n_q/n_kv', a.n_q / kvHeads) : null;
    const wide = dim(a.attn === 'mla' ? 'n_q·d_v' : 'n_q·d_h', a.n_q * dv.v);
    const z = b.in('core', () => {
      b.add('q_h', 'heads', q, ['s', dq], { copies: a.n_q });
      b.add('k_h', 'heads', k, ['s', dq], { copies: kvHeads });
      b.add('v_h', 'heads', v, ['s', dv], { copies: kvHeads });
      b.add('scores', 'scores', ['q_h', 'k_h'], SS);
      let r = b.add('scale', 'map', 'scores', SS);
      if (a.scaling === 'caps') r = b.add('cap', 'map', r, SS);
      r = b.add('mask', 'map', r, SS);
      r = b.add('softmax', 'map', r, SS);
      r = b.add('mix', 'mix', [r, 'v_h'], ['s', dv]);
      if (perGroup) r = b.add('concat_g', 'concat', r, ['s', dim(`n_q/n_kv·${dq.s}`, perGroup.v * dv.v)], { times: [perGroup.v] });
      return r;
    });
    b.add('concat', 'concat', z, ['s', wide], { times: [perGroup ? kvHeads : a.n_q] });
    return b.linear('o', 'concat', 'W_o', wide, d, { bias: a.o_bias });
  };

  const attention = (b, x) => {
    const dh = dim('d_h', a.d_h);
    const q = dim('n_q·d_h', a.n_q * a.d_h);
    const kv = dim('n_kv·d_h', a.n_kv * a.d_h);
    const lanes = { q: b.linear('q', x, 'W_q', d, q, { bias: a.qkv_bias }), k: b.linear('k', x, 'W_k', d, kv, { bias: a.qkv_bias }), v: b.linear('v', x, 'W_v', d, kv, { bias: a.qkv_bias }) };
    for (const [l, size] of [['q', q], ['k', kv]]) {
      if (a.qk_norm !== 'none') lanes[l] = b.norm(`${l}_norm`, lanes[l], ['s', size], { size: a.qk_norm === 'per_head' ? dh : size, as: 'attn' });
      if (a.pos === 'rope') lanes[l] = b.add(`${l}_rope`, 'map', lanes[l], ['s', size]);
    }
    // K (already rotated) and V go through the KV cache.
    const k = b.add('k_cache', 'keep', lanes.k, ['s', kv]);
    const v = b.add('v_cache', 'keep', lanes.v, ['s', kv]);
    return core(b, { q: lanes.q, k, v, dq: dh, dv: dh, kvHeads: a.n_kv });
  };

  // MLA: K and V come from one compressed latent, which is what the cache keeps.
  const mla = (b, x) => {
    const dq = dim('d_nope+d_rope', a.d_nope + a.d_rope);
    const dv = dim('d_v', a.d_v);
    const q = dim('n_q·(d_nope+d_rope)', a.n_q * dq.v);
    const ql = dim('q_lora', a.q_lora);
    const kl = dim('kv_lora', a.kv_lora);
    const dr = dim('d_rope', a.d_rope);
    const rope = (id, from, shape) => (a.pos === 'rope' ? b.add(id, 'map', from, shape) : from);
    let ql_;
    if (a.q_lora) {
      b.linear('q_a', x, 'W_q_a', d, ql);
      b.norm('q_norm', 'q_a', ['s', ql], { as: 'attn' });
      ql_ = b.linear('q', 'q_norm', 'W_q_b', ql, q);
    } else ql_ = b.linear('q', x, 'W_q', d, q);
    ql_ = rope('q_rope', ql_, ['s', q]);
    b.linear('kv_a', x, 'W_kv_a', d, dim('kv_lora+d_rope', a.kv_lora + a.d_rope));
    b.add('k_r', 'part', 'kv_a', ['s', dr]);
    b.add('latent', 'part', 'kv_a', ['s', kl]);
    const kr = rope('k_rope', 'k_r', ['s', dr]);
    b.norm('kv_norm', 'latent', ['s', kl], { as: 'attn' });
    b.add('k_cache', 'keep', kr, ['s', dr]);
    b.add('v_cache', 'keep', 'kv_norm', ['s', kl]);
    b.linear('kv_b', 'v_cache', 'W_kv_b', kl, dim('n_q·(d_nope+d_v)', a.n_q * (a.d_nope + a.d_v)));
    b.add('k_n', 'part', 'kv_b', ['s', dim('n_q·d_nope', a.n_q * a.d_nope)]);
    b.add('v', 'part', 'kv_b', ['s', dim('n_q·d_v', a.n_q * a.d_v)]);
    b.add('k', 'concat', ['k_n', 'k_cache'], ['s', q], { times: [1, a.n_q] }); // every head gets the shared RoPE key
    return core(b, { q: ql_, k: 'k', v: 'v', dq, dv, kvHeads: a.n_q });
  };

  // LFM2: B, C and X from one projection; B ⊙ X through a depthwise convolution, gated by C.
  const conv = (b, x) => b.in('conv', () => {
    b.linear('in', x, 'W_in', d, dim('3·d', 3 * a.d));
    for (const id of ['B', 'C', 'X']) b.add(id, 'part', 'in', X);
    b.add('bx', 'mul', ['B', 'X'], X);
    b.add('state', 'keep', 'bx', X, { values: dim('d·k_conv', a.d * a.k_conv) });
    b.conv('conv', 'state', 'W_conv', d, dim('k_conv', a.k_conv), { out: X });
    b.add('cbx', 'mul', ['conv', 'C'], X);
    return b.linear('out', 'cbx', 'W_out', d, d);
  });

  const mlp = (b, x, ff, { bias = false, copies = 1 } = {}) => {
    const o = { bias, copies };
    const F = ['s', ff];
    if (!gated) {
      b.linear('up', x, 'W_up', d, ff, o);
      b.add('act', 'map', 'up', F);
      return b.linear('down', 'act', 'W_down', ff, d, o);
    }
    b.linear('gate', x, 'W_gate', d, ff, o);
    b.linear('up', x, 'W_up', d, ff, o);
    b.add('act', 'map', 'gate', F);
    b.add('glu', 'mul', ['act', 'up'], F);
    return b.linear('down', 'glu', 'W_down', ff, d, o);
  };

  // Next to experts the dense MLP is a group of its own; alone it is always open.
  const dense = (b, x, alone) => b.in(alone ? undefined : 'mlp', () => mlp(b, x, dim('ff', a.ff), { bias: a.mlp_bias }));

  const moe = (b, x) => {
    const K = ['s', dim('k', a.k)];
    b.linear('router', x, 'W_router', d, E);
    // DeepSeek-V3 (with a bias per expert, for the choice only) and LFM2 score with a sigmoid, the others with a softmax.
    b.add('score', 'map', 'router', ['s', E], { fn: a.router_bias || a.L_conv > 0 ? 'sigmoid' : 'softmax' });
    b.add('topk', 'topk', 'score', K, a.router_bias ? { w: { size: E, slot: 'moe' }, params: a.E } : {});
    const e = b.in('exp', () => mlp(b, x, dim('ff_e', a.ff_e), { copies: a.E }));
    const r = b.add('sum', 'gather', ['topk', e], X);
    if (a.S === 0) return r;
    const ffs = dim('ff_s', a.ff_s);
    b.add('shared', 'block', x, X, { copies: a.S, w: { size: ffs, slot: 'moe' }, params: a.S * (gated ? 3 : 2) * a.d * a.ff_s });
    return b.add('plus', 'add', [r, 'shared'], X);
  };

  // ---------- the block: stages, each with one or more kinds of layer ----------

  // One kind of layer in a stage: norms around a part, and the add back into the stream.
  const kind = (part, slot, symbol, n, pre, post, ops, alone) => {
    const b = build(slot);
    let r = 'x';
    if (pre) r = b.norm('pre', r, X);
    r = ops(b, r, alone);
    if (post) r = b.norm('post', r, X);
    b.add('add', 'add', ['x', r], X);
    return { part, symbol, n, steps: b.steps };
  };
  const stage = (pre, post, ...kinds) => {
    const used = kinds.filter((k) => k[3] > 0);
    return used.map(([part, slot, symbol, n, ops]) => kind(part, slot, symbol, n, pre, post, ops, used.length === 1));
  };
  // Both at once: the MLP reads what attention read, not its output. One norm, when there is one, serves both.
  const together = ([mixer, mSlot, , , mOps], [ffn, fSlot, , , fOps]) => {
    const b = build(mSlot);
    const pre = at.preAttn ? b.norm('pre', 'x', X) : 'x';
    let m = mOps(b, pre, true);
    if (at.postAttn) m = b.norm('post', m, X);
    let f = at.preMlp ? b.norm('pre_mlp', 'x', X) : pre;
    f = b.in(undefined, () => fOps(b, f, true), fSlot);
    if (at.postMlp) f = b.norm('post_mlp', f, X);
    b.add('add', 'add', ['x', m], X);
    b.add('add_mlp', 'add', ['add', f], X);
    return [[{ part: 'parallel', parts: [mixer, ffn], symbol: 'L', n: a.L, steps: b.steps }]];
  };
  const mixers = [['conv', 'conv', 'L_conv', a.L_conv, conv], a.attn === 'mla' ? ['mla', 'attn', 'L_att', a.L - a.L_conv, mla] : ['attention', 'attn', 'L_att', a.L - a.L_conv, attention]];
  const ffns = [['dense', 'mlp', 'L_dense', a.L - a.L_moe, dense], ['moe', 'moe', 'L_moe', a.L_moe, moe]];
  const stages = a.parallel ? together(mixers.find((k) => k[3] > 0), ffns.find((k) => k[3] > 0))
    : [stage(at.preAttn, at.postAttn, ...mixers), stage(at.preMlp, at.postMlp, ...ffns)];

  // ---------- around the block ----------

  const i = build('emb');
  i.add('ids', 'input', [], ['s']);
  let x = i.lookup('emb', 'ids', 'W_emb', V, d);
  if (a.pos === 'learned') {
    i.add('pos_ids', 'input', [], ['s']);
    i.lookup('pos', 'pos_ids', 'W_pos', dim('P', a.P), d, { as: 'pos' });
    x = i.add('emb_pos', 'add', ['emb', 'pos'], X);
  }
  if (a.scaling === 'emb' || a.scaling === 'caps') i.add('emb_scale', 'map', x, X);

  const h = build('head');
  h.norm('final_norm', 'x', X);
  x = h.linear('head', 'final_norm', a.tie ? 'W_embᵀ' : 'W_head', d, V, { tied: a.tie, bias: a.head_bias, as: a.tie ? 'emb' : 'head' });
  if (a.scaling === 'caps') x = h.add('logit_cap', 'map', x, ['s', V]);
  if (a.scaling === 'logits') x = h.add('logit_scale', 'map', x, ['s', V]);
  h.add('probs', 'map', x, ['s', V]);

  const m = build('mtp');
  if (a.n_mtp > 0) m.in('mtp', () => {
    const d2 = dim('2·d', 2 * a.d);
    m.add('next_ids', 'input', [], ['s']);
    m.lookup('emb', 'next_ids', 'W_emb', V, d);
    m.norm('x_norm', 'x', X, { as: 'mtp' });
    m.norm('emb_norm', 'emb', X, { as: 'mtp' });
    m.add('join', 'concat', ['x_norm', 'emb_norm'], ['s', d2]);
    m.linear('proj', 'join', 'W_mtp', d2, d);
    m.add('block', 'block', 'proj', X);
    m.norm('norm', 'block', X, { as: 'mtp' });
    m.linear('head', 'norm', 'W_head', d, V);
  });

  return { input: i.steps, stages, head: h.steps, mtp: m.steps };
}
