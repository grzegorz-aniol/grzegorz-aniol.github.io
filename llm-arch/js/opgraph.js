// Operation graph (SVG): the operations of one forward pass in order, with the shape on every wire.
// Color means learned weights, in the component colors of the parameter bars; steps without weights are
// neutral. Memory kept between tokens (KV cache, conv state) is drawn as a cylinder in the color it has
// in the inference-memory bar.
//
// What is drawn comes from forwardPass (steps.js): operations, shapes and parameters. This file only places
// them: positions are set by hand, per part (PARTS). opGraph(arch, opts) returns { svg, drawn }; `drawn` lists
// every step with its height and, unless it is only a label on a wire, its box, so a test can read the
// connections back from the picture and compare them with the data.

import { t } from './i18n.js';
import { fmtNum } from './expr.js';
import { mlpName, normName as normOf, CAP } from './engine.js';
import { forwardPass, dim } from './steps.js';
import { PARAM_SLOTS as C } from './viz.js';

// Groups that open on click, in drawing order.
export const GROUPS = ['conv', 'core', 'mlp', 'exp', 'mtp'];
// Positions of the KV cache and the conv state in the inference-memory bar, which colors by position.
const MEM = { kv: 2, state: 3 };

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

// n_kv -> n with a small kv below the line, as in the results table.
const SUB = /([A-Za-z]+)_([A-Za-z0-9_]+)/g;
function rich(s) {
  let out = '';
  let last = 0;
  let low = false;
  const plain = (x) => { if (x) { out += low ? `<tspan dy="-2">${esc(x)}</tspan>` : esc(x); low = false; } };
  for (const m of s.matchAll(SUB)) {
    plain(s.slice(last, m.index) + m[1]);
    out += `<tspan class="o-sub" dy="2">${esc(m[2].replace(/_/g, ','))}</tspan>`;
    low = true;
    last = m.index + m[0].length;
  }
  plain(s.slice(last));
  return out;
}
// Rough text widths: the SVG is built as a string, without measuring.
const width = (s, px) => s.replace(SUB, '$1').length * px + [...s.matchAll(SUB)].reduce((w, m) => w + m[2].length * px * 0.75, 0);
const MONO = 6.05;
const SANS = 6.2;

export function opGraph(a, { sym = true, open = new Set(), kvTok = null } = {}) {
  const W = 500;
  const SX = 40; // residual stream
  const RAIL = 479; // the input of a parallel MLP, on its way past attention
  const CX = 290; // center of every branch
  const wires = [];
  const back = []; // [depth, svg]: frames of groups, outer ones first
  const over = []; // group headers, above the wires
  const drawn = []; // { part, id, y, box: [left, top, right, bottom], label, group: when it is closed }
  const pass = forwardPass(a);
  let y = 8;

  // The steps of the part being drawn, by id. `x` is the residual stream.
  let cur;
  const use = (part, steps) => { cur = { part, steps: new Map(steps.map((s) => [s.id, s])) }; };
  const step = (id) => {
    const s = id === 'x' ? { out: ['s', d] } : cur.steps.get(id);
    if (!s) throw new Error(`${cur.part} has no step ${id}`);
    return s;
  };
  const mark = (yy, ids, box, label) => [].concat(ids ?? []).forEach((id) => drawn.push({ part: cur.part, id: step(id).id, y: yy, box, label }));
  // A closed group is one box that stands for all its steps.
  const markGroup = (key, box) => [...cur.steps.values()].filter((z) => z.group === key).forEach((z) => drawn.push({ part: cur.part, id: z.id, y: box[1], box, group: key }));

  const show = (x) => (sym ? x.s : fmtNum(x.v));
  const shape = (...xs) => `[${xs.map((x) => (typeof x === 'string' ? x : show(x))).join(', ')}]`;
  const symShape = (...xs) => `[${xs.map((x) => (typeof x === 'string' ? x : x.s)).join(', ')}]`;
  const numShape = (...xs) => `[${xs.map((x) => (typeof x === 'string' ? x : fmtNum(x.v))).join(', ')}]`;
  // Tooltips give both forms, whatever the labels show.
  const both = (...xs) => (xs.some((x) => typeof x !== 'string') ? `${symShape(...xs)} = ${numShape(...xs)}` : symShape(...xs));
  const tipA = (s) => (s ? ` data-tip="${esc(s)}"` : '');
  // The shape a step returns, as a label and as a tooltip.
  const out = (id) => shape(...step(id).out);
  const outBoth = (id) => both(...step(id).out);
  const outSym = (id) => symShape(...step(id).out);
  const size = (id) => step(id).out.at(-1);
  const count = (symbol, value) => (sym ? `× ${symbol} = ${fmtNum(value)}` : `× ${fmtNum(value)}`);

  const d = dim('d', a.d);
  const normName = normOf(a);
  const act = { silu: 'SiLU', gelu: 'GELU', relu: 'ReLU' }[a.act];
  const L_att = a.L - a.L_conv;

  // ---------- drawing primitives ----------

  const text = (x, yy, s, cls = '', anchor = 'start') => wires.push(`<text x="${x}" y="${yy}" class="${cls}" text-anchor="${anchor}">${rich(s)}</text>`);
  // Each takes the id of the step it draws, where it draws one.

  // A wire through points. `label` is a shape, placed right of the last segment unless told otherwise.
  const wire = (pts, { label, lx, ly, anchor = 'start', tip, cls = 'o-w', arrow = true, id } = {}) => {
    mark(pts.at(-1)[1], id, undefined, label);
    const path = `M${pts.map((p) => p.join(' ')).join(' L')}`;
    if (tip) wires.push(`<path d="${path}" class="o-hit"${tipA(tip)}/>`);
    wires.push(`<path d="${path}" class="${cls}"/>`);
    const [x1, y1] = pts.at(-2);
    const [x2, y2] = pts.at(-1);
    if (arrow) wires.push(`<path d="M0 0 L-6 -3.2 L-6 3.2 Z" class="o-ah${cls === 'o-stream' ? ' o-ah-s' : ''}" transform="translate(${x2} ${y2}) rotate(${Math.atan2(y2 - y1, x2 - x1) * 180 / Math.PI})"/>`);
    if (label) text(lx ?? x1 + 6, ly ?? (y1 + y2) / 2 + 3, label, 'o-mono', anchor);
  };
  const line = (path) => wires.push(`<path d="${path}" class="o-w"/>`);
  // One source feeding several lanes: a bus with a drop into each lane. Returns where the lanes start.
  const fan = (from, yy, lanes, through = []) => {
    const bus = yy + 10;
    line(`M${from} ${yy} V${bus} M${Math.min(from, ...lanes)} ${bus} H${Math.max(from, ...lanes)}`);
    lanes.forEach((x) => wire([[x, bus], [x, bus + 12]], { arrow: !through.includes(x) }));
    return bus + 12;
  };
  const pill = (cx, top, s, kind, tip, id, slot) => {
    const w = Math.max(40, width(s, SANS) + 18);
    mark(top, id, [cx - w / 2, top, cx + w / 2, top + 20], s);
    const style = slot ? ` style="fill:color-mix(in srgb, var(--c${slot}) 30%, var(--panel));stroke:var(--c${slot})"` : '';
    wires.push(`<g class="o-hov"${tipA(tip)}><rect x="${cx - w / 2}" y="${top}" width="${w}" height="20" rx="10" class="o-pill ${kind}"${style}/><text x="${cx}" y="${top + 14}" text-anchor="middle">${rich(s)}</text></g>`);
    return top + 20;
  };
  const circle = (cx, cy, s, tip, id) => {
    mark(cy, id, [cx - 9, cy - 9, cx + 9, cy + 9], s);
    wires.push(`<g class="o-hov"${tipA(tip)}><circle cx="${cx}" cy="${cy}" r="9" class="o-circ"/><text x="${cx}" y="${cy + 4.5}" class="o-op" text-anchor="middle">${s}</text></g>`);
  };
  // Glyph sides follow the matrix: height = input size, width = output size, on a log scale.
  const side = (n) => clamp(6 + 6 * Math.log2(n / 128), 8, 50);
  // A learned weight matrix, its label on one side (in two lines when `room` is too small for one).
  const matrix = (cx, top, id, what, { left = false, room = 200, op, times = '' } = {}) => {
    const { name, rows: rin, cols: cout, bias, tied } = step(id).w;
    const slot = C[step(id).w.slot];
    const w = side(cout.v);
    const h = side(rin.v);
    const x = cx - w / 2;
    mark(top, id, [x, top, x + w, top + h]);
    const n = rin.v * cout.v;
    const tip = [what, op ?? `${symShape('s', rin)} × ${symShape(rin, cout)} → ${symShape('s', cout)}`,
      tied && bias ? `${fmtNum(cout.v)} ${t('parameters')} (${t('bias')})` : !tied ? `${rin.s} × ${cout.s} = ${fmtNum(rin.v)} × ${fmtNum(cout.v)} = ${fmtNum(n)} ${t('parameters')}${bias ? ` + ${fmtNum(cout.v)} (${t('bias')})` : ''}` : t('no parameters of its own'),
      times].filter(Boolean).join('\n');
    const grid = [1, 2, 3].map((i) => `<path d="M${x} ${top + (h * i) / 4} h${w}" class="o-grid" style="stroke:var(--c${slot})"/>`).join('');
    const tx = left ? x - 6 : x + w + 6;
    const an = left ? 'end' : 'start';
    const full = `${show(rin)} × ${show(cout)}`;
    const dims = width(full, MONO) > room ? [`${show(rin)} ×`, show(cout)] : [full];
    const ty = top + h / 2 + (dims.length === 1 ? -1 : -7);
    const labels = [`<text x="${tx}" y="${ty}" class="o-strong" text-anchor="${an}">${rich(name + (bias ? ' + b' : ''))}</text>`,
      ...dims.map((s, i) => `<text x="${tx}" y="${ty + 12 * (i + 1)}" class="o-mono" text-anchor="${an}">${rich(s)}</text>`)];
    wires.push(`<g class="o-hov"${tipA(tip)}><rect x="${x}" y="${top}" width="${w}" height="${h}" rx="2" class="o-mat${tied ? ' o-dash' : ''}" style="fill:color-mix(in srgb, var(--c${slot}) 36%, var(--panel));stroke:var(--c${slot})"/>${grid}${labels.join('')}</g>`);
    return top + h;
  };
  // A frame around a group: ghost copies behind it when it repeats, a count badge, a title, and a + when it opens.
  const group = (x, top, w, h, badge, title, { key, depth = 1, slot, x0 = 8, repeats = true } = {}) => {
    const ghost = (o) => `<rect x="${x + o}" y="${top + o}" width="${w}" height="${h}" rx="10" class="o-ghost"/>`;
    back.push([depth, `${repeats ? ghost(6) + ghost(3) : ''}<rect x="${x}" y="${top}" width="${w}" height="${h}" rx="10" class="o-group${repeats ? '' : ' o-alt'}"${slot ? ` style="stroke:var(--c${slot})"` : ''}/>`]);
    const bw = width(badge, 6.3) + 12;
    const head = `<rect x="${x + x0}" y="${top + 6}" width="${bw}" height="17" rx="8.5" class="o-badge"/><text x="${x + x0 + bw / 2}" y="${top + 18.5}" text-anchor="middle" class="o-badge-t">${rich(badge)}</text><text x="${x + x0 + bw + 6}" y="${top + 18.5}" class="o-muted o-halo">${rich(title)}</text>`;
    if (!key) { over.push(head); return; }
    const on = open.has(key);
    const label = `${t(on ? 'Close group' : 'Open group')}: ${title}`;
    over.push(`<g class="o-tog" data-toggle="${key}" role="button" tabindex="0" aria-expanded="${on}" aria-label="${esc(label)}">${head}<rect x="${x + w - 25}" y="${top + 6}" width="18" height="18" rx="5" class="o-tog-b"/><text x="${x + w - 16}" y="${top + 19}" text-anchor="middle" class="o-strong">${on ? '−' : '+'}</text></g>`);
  };
  // What a closed group shows instead of its operations; a click on it opens the group too.
  // `foot`: from its top to the bottom of the frame.
  const summary = (x, top, w, s, key, tip, foot = 36) => {
    markGroup(key, [x, top, x + w, top + foot]);
    wires.push(`<g class="o-hov o-click" data-toggle="${key}"${tipA(tip)}><rect x="${x}" y="${top}" width="${w}" height="26" rx="8" class="o-pill"/><text x="${x + w / 2}" y="${top + 17}" text-anchor="middle">${rich(s)}</text></g>`);
    return top + 26;
  };
  // Memory kept between tokens.
  const store = (x, top, w, cx, name, values, slot, tip, ids) => {
    const h = 36;
    ids.forEach((id, i) => mark(top, id, [x + (i * w) / ids.length, top, x + ((i + 1) * w) / ids.length, top + h])); // side by side
    wires.push(`<g class="o-hov"${tipA(tip)}><path d="M${x} ${top + 5} a${w / 2} 5 0 0 1 ${w} 0 v${h - 10} a${w / 2} 5 0 0 1 ${-w} 0 z" class="o-store" style="stroke:var(--c${slot})"/><path d="M${x} ${top + 5} a${w / 2} 5 0 0 0 ${w} 0" class="o-store-l" style="stroke:var(--c${slot})"/><text x="${cx}" y="${top + 20}" text-anchor="middle" class="o-strong">${rich(name)}</text><text x="${cx}" y="${top + 31}" text-anchor="middle" class="o-mono">${rich(values)}</text></g>`);
    return top + h;
  };
  const norm = (cx, top, s, where, id) => {
    const { w: { size: g, slot, type, vecs }, params: n } = step(id);
    const f = { rmsnorm: 'x / rms(x) · γ', layernorm: '(x − mean(x)) / std(x) · γ + β', layernorm_w: '(x − mean(x)) / std(x) · γ' }[type];
    return pill(cx, top, s, 'o-norm', `${normOf({ norm: type })} (${where}): ${f}\n${vecs === 1 ? '' : '2 · '}${g.s} = ${fmtNum(n)} ${t('parameters')}`, id, C[slot]);
  };

  // ---------- input ----------

  use('input', pass.input);
  text(CX, y + 11, t('token ids'), 'o-strong', 'middle');
  y += 16;
  const learned = a.pos === 'learned';
  if (learned) text(128, y - 5, t('positions'), 'o-strong', 'middle');
  wire([[CX, y], [CX, y + 18]], { id: 'ids', label: out('ids'), tip: t('one id per token; s = tokens in the sequence (batch left out)') });
  const gather = t('each token id picks one row: a lookup, not a multiplication');
  let bottom = matrix(CX, y + 20, 'emb', t('Token embedding'), { op: gather });
  if (learned) {
    wire([[128, y], [128, y + 18]], { id: 'pos_ids', label: out('pos_ids') });
    const pb = matrix(128, y + 20, 'pos', t('Position embedding (learned)'), { op: t('each position picks one row: a lookup, not a multiplication') });
    const sum = Math.max(bottom, pb) + 20;
    wire([[CX, bottom], [CX, sum - 10]], { label: out('emb') });
    wire([[128, pb], [128, sum], [CX - 10, sum]], { label: out('pos'), lx: 134, ly: sum - 5 });
    circle(CX, sum, '+', `${t('element-wise sum')}: ${outBoth('emb_pos')}`, 'emb_pos');
    bottom = sum + 9;
  } else {
    text(CX - side(d.v) / 2 - 7, y + 20 + side(a.V) / 2 + 3, t('pick rows'), 'o-muted', 'end');
  }
  if (a.scaling === 'emb' || a.scaling === 'caps') {
    wire([[CX, bottom], [CX, bottom + 18]], { label: out('emb_scale') });
    bottom = pill(CX, bottom + 20, sym ? '× √d' : `× √${fmtNum(a.d)}`, '', `${t('the embedding is multiplied by a constant')}: √d = √${fmtNum(a.d)}`, 'emb_scale');
  }
  const blockTop = bottom + 26;
  wire([[CX, bottom], [CX, bottom + 12], [SX, bottom + 12], [SX, blockTop + 34]], {
    cls: 'o-stream', arrow: false, label: `x ${shape('s', d)}`, lx: SX + 8, ly: bottom + 7,
    tip: `${t('Residual stream: one vector per token. Every sublayer reads it and adds its output back.')}\nx ${both('s', d)}`,
  });
  y = blockTop + 34;

  // ---------- one sublayer: leaves the stream, optional norms, the operations, back through + ----------

  const sublayer = ({ part, steps }) => {
    const { what, before, after, draw } = PARTS[part];
    use(part, steps);
    const has = (id) => cur.steps.has(id);
    wire([[SX, y], [CX, y], [CX, y + 14]], { tip: `${t('the stream is read by: {what}', { what })}\nx ${outBoth('x')}`, arrow: has('pre') });
    y += 14;
    if (has('pre')) y = norm(CX, y, normName, before, 'pre');
    join(draw(y), what, after, 'post', 'add');
  };
  // From where a part ends ({ x, y }), through its norm if it has one, back into the stream.
  const join = (end, what, after, post, add, note = '') => {
    y = end.y;
    if (cur.steps.has(post)) {
      wire([[end.x, y], [end.x, y + 18]], { label: out(post) });
      y = norm(end.x, y + 20, normName, after, post);
    }
    const plus = y + 22;
    wire([[end.x, y], [end.x, plus], [SX + 10, plus]], { label: out(add), lx: end.x + 6, ly: y + 14, tip: `${t('output of: {what}', { what })}\n${outBoth(add)}` });
    circle(SX, plus, '+', `${t('Residual add')}: x ← x + ${what}(x)\n${outBoth(add)}${note}`, add);
    y = plus + 22;
  };
  // Attention and MLP on one input: the input branches off before attention and passes it on a rail at the
  // right, so the MLP does not read the stream that attention has already been added to.
  const parallel = ({ part, parts, steps }) => {
    const [mixer, mlpPart] = parts.map((p) => PARTS[p]);
    use(part, steps);
    const has = (id) => cur.steps.has(id);
    const shared = has('pre') && !has('pre_mlp');
    wire([[SX, y], [CX, y], [CX, y + 14]], { tip: `${t('the stream is read once, by: {what}', { what: `${mixer.what}, ${mlpPart.what}` })}\nx ${outBoth('x')}`, arrow: has('pre') });
    let rail = y;
    if (!shared) line(`M${CX} ${y} H${RAIL}`);
    y += 14;
    if (has('pre')) y = norm(CX, y, normName, shared ? t('before attention and the MLP, shared') : mixer.before, 'pre');
    if (shared) {
      rail = y + 10;
      line(`M${CX} ${y} V${rail} H${RAIL}`);
      y = rail;
    }
    join(mixer.draw(y), mixer.what, mixer.after, 'post', 'add');
    const input = shared ? 'pre' : 'x';
    wire([[RAIL, rail], [RAIL, y], [CX, y], [CX, y + 14]], {
      arrow: has('pre_mlp'), label: `${t('same input')} ${out(input)}`, lx: RAIL - 6, ly: y - 6, anchor: 'end',
      tip: `${t('the same input as attention: the output of attention is not part of it')}\n${outBoth(input)}`,
    });
    y += 14;
    if (has('pre_mlp')) y = norm(CX, y, normName, mlpPart.before, 'pre_mlp');
    join(mlpPart.draw(y), mlpPart.what, mlpPart.after, 'post_mlp', 'add_mlp', `\n${t('the MLP was given the input of the block, not this sum')}`);
  };
  // One of several kinds of layer: the whole sublayer in its own frame, labelled with its share of the layers.
  const framed = (kind) => {
    const top = y;
    y += 32;
    sublayer(kind);
    const share = `${fmtNum(kind.n)} / ${fmtNum(a.L)}`;
    group(56, top, W - 56 - 16, y - 34 - top + 24, sym ? `${kind.symbol} = ${share}` : share, `${t('layers')}: ${PARTS[kind.part].title}`, { depth: 0.6, repeats: false });
    y += 2;
  };

  // ---------- attention ----------

  // Scores, softmax and the weighted sum, per head. Lanes bring Q, K and V in at (x, from).
  const core = ({ QX, KX, VX, from }) => {
    const [dq, dv] = [size('q_h'), size('v_h')];
    const [nq, nkv] = [step('q_h').copies, step('k_h').copies];
    const type = nkv === nq ? 'mha' : nkv === 1 ? 'mqa' : 'gqa';
    const gx = 68;
    const gw = 396;
    const top = from + 14;
    const per = type === 'gqa' ? dim('n_q/n_kv', a.n_q / a.n_kv) : null;
    const perText = per ? fmtNum(Math.round(per.v * 100) / 100) : '';
    const head = { gqa: [count('n_kv', a.n_kv), t('KV groups, {n} query heads each', { n: perText })], mqa: [count('n_q', a.n_q), t('query heads, one shared K and V')], mha: [count('n_q', a.n_q), t('heads')] }[type];
    const div = a.q_scale > 0 ? dim('q_scale', a.q_scale) : dq;
    const root = sym ? (/\+/.test(div.s) ? `√(${div.s})` : `√${div.s}`) : `√${fmtNum(div.v)}`;
    const caps = a.scaling === 'caps';
    const capTip = `${t('soft cap: keeps the scores between −{c} and {c}', { c: CAP.scores })}: ${CAP.scores} · tanh(x / ${CAP.scores})`;
    const swa = a.L_swa > 0 ? [sym ? 'W' : fmtNum(a.W), sym ? `L_swa = ${fmtNum(a.L_swa)}` : fmtNum(a.L_swa)] : null;
    const maskTip = `${t('causal mask: −∞ for later tokens, so token i sees tokens up to i')}${swa ? `\n${t('in {n} of {L} layers only the last W = {W} tokens (sliding window)', { n: fmtNum(a.L_swa), L: fmtNum(a.L), W: fmtNum(a.W) })}` : ''}`;
    const softTip = t('softmax over each row: weights of 0 to 1 that sum to 1 for every query token');
    const sub = type === 'gqa' ? 'g' : type === 'mha' ? 'h' : '';
    const named = (x) => (sub ? `${x}_${sub}` : x);
    if (!open.has('core')) {
      for (const x of [QX, KX, VX]) wire([[x, from], [x, top + 30]]);
      const b = summary(gx + 12, top + 32, gw - 24, caps ? `softmax(cap(Q·Kᵀ / ${root}) + mask) · V` : `softmax(Q·Kᵀ / ${root} + mask) · V`, 'core',
        `${t('scaled dot-product attention, in every head')}\nQ_h·${named('K')}ᵀ: ${outSym('q_h')} × ${symShape(dq, 's')} → ${outSym('scores')}${caps ? `\n${capTip}` : ''}\n${maskTip}\n${softTip}\n· ${named('V')}: ${outSym('softmax')} × ${outSym('v_h')} → ${outSym('mix')}`, swa ? 48 : 36);
      let end = b + 10;
      if (swa) { text(gx + gw / 2, b + 13, t('mask: last {W} tokens in {n} of {L} layers', { W: swa[0], n: swa[1], L: fmtNum(a.L) }), 'o-mono', 'middle'); end += 12; }
      group(gx, top, gw, end - top, ...head, { key: 'core', slot: C.attn, x0: QX + 10 - gx });
      return { x: CX, y: end };
    }
    const ix = gx + 10;
    const iw = 174;
    const QH = per ? ix + iw / 2 : 128;
    let r = top + (per ? 92 : 66);
    wire([[QX, from], [QX, top + 33], [QH, top + 33], [QH, r - 10]], { id: 'q_h', label: `Q_h ${out('q_h')}`, lx: QH + 6, ly: r - 17, tip: `${t('one query head')}: ${outBoth('q_h')}` });
    const shared = per ? t('shared by the query heads of the group') : type === 'mqa' ? t('shared by all query heads') : t('one head');
    wire([[KX, from], [KX, r], [QH + 11, r]], { id: 'k_h', label: `${named('K')}ᵀ ${shape(dq, 's')}`, lx: KX + 6, ly: r - 3, tip: `${named('K')} ${outBoth('k_h')}, ${shared}` });
    circle(QH, r, '×', `Q_h·${named('K')}ᵀ: ${outSym('q_h')} × ${symShape(dq, 's')} → ${outSym('scores')}\n${t('score of every query token against every key token')}`, 'scores');
    wire([[QH, r + 9], [QH, r + 26]], { label: out('scores'), tip: t('attention scores of one head: grow with the square of the sequence') });
    r = pill(QH, r + 28, `÷ ${root}`, '', `${t('scaling, so the softmax does not saturate')}: √${fmtNum(div.v)}${a.attn === 'mla' ? `\n${t('YaRN models also multiply the scores by a constant, not drawn here')}` : ''}`, 'scale');
    wire([[QH, r], [QH, r + 10]]);
    if (caps) {
      r = pill(QH, r + 12, 'soft cap', '', capTip, 'cap');
      wire([[QH, r], [QH, r + 10]]);
    }
    if (swa) {
      text(264, r + 22, t('last {W} tokens', { W: swa[0] }), 'o-mono');
      text(264, r + 34, t('in {n} of {L} layers', sym ? { n: 'L_swa', L: 'L' } : { n: swa[1], L: fmtNum(a.L) }), 'o-mono');
    }
    r = pill(QH, r + 12, t('+ causal mask'), '', maskTip, 'mask');
    wire([[QH, r], [QH, r + 10]]);
    r = pill(QH, r + 12, 'softmax', 'o-nl', softTip, 'softmax');
    wire([[QH, r], [QH, r + 18]], { label: out('softmax'), tip: t('attention weights of one head') });
    r += 28;
    wire([[VX, from], [VX, r], [QH + 11, r]], { id: 'v_h', label: `${named('V')} ${out('v_h')}`, lx: VX + 6, ly: r - 3, tip: `${named('V')} ${outBoth('v_h')}, ${shared}` });
    circle(QH, r, '×', `${t('weighted sum of the values')}: ${outSym('softmax')} × ${outSym('v_h')} → ${outSym('mix')}`, 'mix');
    wire([[QH, r + 9], [QH, r + 28]], { label: out('mix'), tip: `${t('output of one head')}: ${outBoth('mix')}`, arrow: !per });
    r += 30;
    if (per) {
      group(ix, top + 40, iw, r + 2 - top - 40, `× ${sym ? per.s : perText}`, t('query heads'), { depth: 2, slot: C.attn });
      r += 2;
      wire([[QH, r], [QH, r + 34]], { id: 'concat_g', label: out('concat_g'), ly: r + 30, tip: `${t('output of one group')}: ${outBoth('concat_g')}` });
      text(QH + 6, r + 18, t('concat'), 'o-muted');
      r += 38;
    }
    group(gx, top, gw, r - top, ...head, { key: 'core', slot: C.attn, x0: QX + 10 - gx });
    return { x: QH, y: r };
  };

  const kvTip = (values, v) => [t('KV cache: kept for every token, so a new token computes only its own K and V'),
    `${values} = ${fmtNum(v)} ${t('values per token, one layer')}`,
    kvTok == null ? '' : `kv_tok = ${fmtNum(kvTok)} B ${t('per token, all layers')}`].filter(Boolean).join('\n');

  // After the heads: concat and the output projection.
  const project = (o) => {
    const yy = o.y + 14;
    text(CX + 6, yy + 4, t('concat'), 'o-muted');
    wire([[o.x, o.y], [o.x, yy - 6], [CX, yy - 6], [CX, yy + 22]], { id: 'concat', label: out('concat'), lx: CX + 6, ly: yy + 17, tip: `${t('all heads side by side')}: ${outBoth('concat')}` });
    return { x: CX, y: matrix(CX, yy + 24, 'o', t('output projection')) };
  };

  const standard = (top) => {
    const [QX, KX, VX] = [128, 260, 386];
    const start = fan(CX, top, [QX, KX, VX]);
    const ends = [matrix(QX, start, 'q', t('Q projection'), { room: 84 }), matrix(KX, start, 'k', t('K projection'), { room: 84 }), matrix(VX, start, 'v', t('V projection'), { room: a.parallel ? 56 : 84 })];
    let yy = Math.max(...ends);
    const steps = [];
    if (a.qk_norm !== 'none') steps.push((x, s, l) => norm(x, s, t(a.qk_norm === 'per_head' ? 'norm per head' : 'norm'), 'QK-norm', `${l}_norm`));
    if (a.pos === 'rope') steps.push((x, s, l) => {
      const layers = a.L_norope > 0 ? `${L_att - a.L_norope} / ${L_att}` : '';
      if (layers && !a.rope_dim) text(x + 32, s + 14, layers, 'o-mono');
      const part = layers || (sym ? 'rope_dim' : fmtNum(a.rope_dim));
      return pill(x, s, a.rope_dim > 0 ? `RoPE (${part})` : 'RoPE', '', `${t('RoPE: rotates Q and K by an angle that grows with the position; no parameters')}${a.L_norope > 0 ? `\n${t('only in {n} of {L} attention layers; the others skip it', { n: L_att - a.L_norope, L: L_att })}` : ''}${a.rope_dim > 0 ? `\n${t('only on the first rope_dim = {n} of the d_h = {d_h} values of each head', { n: a.rope_dim, d_h: a.d_h })}` : ''}`, `${l}_rope`);
    });
    // Next to the rail the size of W_v takes two lines, which need more room under a small matrix.
    const drop = yy + 18 + (a.parallel ? Math.max(0, 16 - (yy - start) / 2) : 0);
    wire([[QX, yy], [QX, drop]], { label: out('q'), ly: drop - 6, tip: `Q ${outBoth('q')}: n_q = ${a.n_q}, d_h = ${a.d_h}`, arrow: steps.length > 0 });
    wire([[KX, yy], [KX, drop]], { label: out('k'), ly: drop - 6, tip: `K ${outBoth('k')}: n_kv = ${a.n_kv}, d_h = ${a.d_h}`, arrow: steps.length > 0 });
    wire([[VX, yy], [VX, drop]], { label: out('v'), ly: drop - 6, tip: `V ${outBoth('v')}: n_kv = ${a.n_kv}, d_h = ${a.d_h}`, arrow: false });
    yy = drop;
    steps.forEach((place, i) => {
      if (i) { for (const x of [QX, KX]) wire([[x, yy], [x, yy + 10]]); yy += 10; }
      place(QX, yy + 2, 'q');
      yy = place(KX, yy + 2, 'k');
    });
    // K (already rotated) and V go through the KV cache.
    const cache = yy + 12;
    line(`M${VX} ${drop} V${cache}`);
    for (const x of [KX, VX]) wire([[x, yy], [x, cache]]);
    const kept = size('k_cache').v + size('v_cache').v;
    const end = store(KX - 26, cache + 1, VX - KX + 52, (KX + VX) / 2, 'KV cache', sym ? '2·n_kv·d_h' : fmtNum(kept), MEM.kv, kvTip('2 · n_kv · d_h', kept), ['k_cache', 'v_cache']);
    line(`M${QX} ${yy} V${end}`);
    return project(core({ QX, KX, VX, from: end }));
  };

  // MLA: K and V come from one compressed latent, which is what the cache keeps.
  const latent = (top) => {
    const [QX, KX, VX] = [116, 262, 392];
    const DX = 327; // KV compression, between its two outputs
    const start = fan(CX, top, [QX, DX]);
    const qb = a.q_lora ? matrix(QX, start, 'q_a', t('Q compression'), { room: 90 }) : matrix(QX, start, 'q', t('Q projection'), { room: 90 });
    const kb = matrix(DX, start, 'kv_a', t('KV compression: the latent and one RoPE key shared by all heads'), { room: 120 });
    const split = kb + 10;
    line(`M${DX} ${kb} V${split} M${KX} ${split} H${VX}`);
    const row = split + 24;
    wire([[KX, split], [KX, row]], { id: 'k_r', label: out('k_r'), tip: `${t('RoPE part of the key, shared by all heads')}: ${outBoth('k_r')}`, ly: split + 15 });
    wire([[VX, split], [VX, row]], { id: 'latent', label: out('latent'), tip: `${t('compressed latent of K and V')}: ${outBoth('latent')}`, ly: split + 15 });
    const ropeTip = t('RoPE: rotates Q and K by an angle that grows with the position; no parameters');
    const rope = a.pos === 'rope';
    const r1 = row + 22;
    if (rope) pill(KX, row + 2, 'RoPE', '', ropeTip, 'k_rope'); else line(`M${KX} ${row} V${r1}`);
    norm(VX, row + 2, 'RMSNorm', 'kv_lora', 'kv_norm');
    const cache = r1 + 12;
    wire([[KX, r1], [KX, cache]]);
    wire([[VX, r1], [VX, cache]]);
    const cw = size('k_cache').v + size('v_cache').v;
    const c1 = store(KX - 26, cache + 1, VX - KX + 52, DX, 'KV cache', sym ? 'kv_lora+d_rope' : fmtNum(cw), MEM.kv,
      `${kvTip('kv_lora + d_rope', cw)}\n${t('MLA keeps the latent instead of K and V')}`, ['k_cache', 'v_cache']);
    // Decompression: K without RoPE and V for every head.
    wire([[VX, c1], [VX, c1 + 12]]);
    const ub = matrix(VX, c1 + 14, 'kv_b', t('from the latent to K and V of every head'), { room: 60, left: true });
    const join = ub + 34;
    line(`M${VX} ${ub} V${join}`);
    wire([[VX, join], [KX + 11, join]], { id: 'k_n', label: out('k_n'), lx: VX - 6, anchor: 'end', ly: join - 5, tip: `${t('part of K without RoPE')}: ${outBoth('k_n')}` });
    wire([[KX, c1], [KX, join - 10]], { tip: `${t('RoPE part of the key, shared by all heads')}: ${outBoth('k_cache')}` });
    circle(KX, join, '‖', `${t('concat in every head')}: d_nope + d_rope = ${a.d_nope} + ${a.d_rope} = ${size('k_h').v}`, 'k');
    const end = join + 26;
    line(`M${KX} ${join + 9} V${end}`);
    wire([[VX, join], [VX, end]], { id: 'v', label: out('v'), ly: join + 17, tip: `V ${outBoth('v')}`, arrow: false });
    // The Q lane, spread over the same height.
    let qy = qb;
    if (a.q_lora) {
      wire([[QX, qy], [QX, qy + 18]], { label: out('q_a'), tip: outBoth('q_a') });
      qy = norm(QX, qy + 20, 'RMSNorm', 'q_lora', 'q_norm');
      wire([[QX, qy], [QX, qy + 10]]);
      qy = matrix(QX, qy + 12, 'q', t('from the compressed Q to every head'), { room: 60 });
    }
    const turn = Math.max(qy + 26, join - 12);
    wire([[QX, qy], [QX, turn]], { label: out('q'), ly: qy + 16, tip: `Q ${outBoth('q')}` });
    const ry = turn + 22;
    if (!rope) line(`M${QX} ${turn} V${ry}`);
    else pill(QX, turn + 2, 'RoPE (d_rope)', '', `${ropeTip}\n${t('only on the last d_rope values of each head')}`, 'q_rope');
    const from = Math.max(end, ry);
    line(`M${QX} ${ry} V${from} M${KX} ${end} V${from} M${VX} ${end} V${from}`);
    return project(core({ QX, KX, VX, from }));
  };

  // ---------- short convolution (LFM2) ----------

  const conv = (top) => {
    const gx = 68;
    const gw = 396;
    const gt = top + 14;
    const head = [sym ? `k_conv = ${fmtNum(a.k_conv)}` : `k = ${fmtNum(a.k_conv)}`, t('gated short convolution')];
    if (!open.has('conv')) {
      wire([[CX, top], [CX, gt + 30]]);
      const b = summary(gx + 12, gt + 32, gw - 24, `${t('conv')}(B ⊙ X) ⊙ C · W_out`, 'conv',
        t('B, C and X come from one projection; B ⊙ X goes through a depthwise convolution over the last k_conv tokens, then C gates the result'));
      group(gx, gt, gw, b + 10 - gt, ...head, { key: 'conv', depth: 1, slot: C.conv, repeats: false });
      return { x: CX, y: b + 10 };
    }
    wire([[CX, top], [CX, gt + 34]]);
    let r = matrix(CX, gt + 36, 'in', t('input projection to three parts: B, C and X'));
    const [LX, RX] = [130, 400];
    const bus = r + 10;
    line(`M${CX} ${r} V${bus} M${LX} ${bus} H${RX}`);
    const m1 = bus + 40;
    wire([[CX, bus], [CX, m1 - 10]], { id: 'B', label: `B ${out('B')}`, ly: bus + 16 });
    wire([[RX, bus], [RX, m1], [CX + 11, m1]], { id: 'X', label: `X ${out('X')}`, lx: RX + 6, ly: bus + 16 });
    circle(CX, m1, '⊙', `${t('element-wise product')} B ⊙ X: ${outBoth('bx')}`, 'bx');
    wire([[CX, m1 + 9], [CX, m1 + 20]]);
    r = store(CX - 62, m1 + 21, 124, CX, t('conv state'), show(step('state').values), MEM.state,
      `${t('the last k_conv inputs per channel, per sequence: does not grow with T')}\nd · k_conv = ${fmtNum(step('state').values.v)}`, ['state']);
    wire([[CX, r], [CX, r + 12]]);
    r = matrix(CX, r + 14, 'conv', t('depthwise convolution: each channel mixes its own last k_conv tokens'), { op: `${outSym('state')} → ${outSym('conv')}` });
    const m2 = r + 28;
    wire([[CX, r], [CX, m2 - 10]], { label: out('conv') });
    wire([[LX, bus], [LX, m2], [CX - 11, m2]], { id: 'C', label: `C ${out('C')}`, lx: LX + 6, ly: bus + 16 });
    circle(CX, m2, '⊙', `${t('element-wise product')}, C: ${outBoth('cbx')}`, 'cbx');
    wire([[CX, m2 + 9], [CX, m2 + 20]]);
    r = matrix(CX, m2 + 22, 'out', t('output projection'));
    group(gx, gt, gw, r + 10 - gt, ...head, { key: 'conv', depth: 1, slot: C.conv, repeats: false });
    line(`M${CX} ${r} V${r + 10}`);
    return { x: CX, y: r + 10 };
  };

  // ---------- MLP and experts ----------

  // The MLP matrices between lanes; returns the bottom of the down projection at `mid`.
  const mlp = (top, [gx, ux, mid], opt = {}) => {
    if (a.mlp !== 'gated') {
      wire([[mid, top], [mid, top + 12]]);
      let r = matrix(mid, top + 14, 'up', t('up projection'), opt);
      wire([[mid, r], [mid, r + 18]], { label: out('up') });
      r = pill(mid, r + 20, act, 'o-nl', t('activation, element by element; no parameters'), 'act');
      wire([[mid, r], [mid, r + 18]], { label: out('act') });
      return matrix(mid, r + 20, 'down', t('down projection'), opt);
    }
    const start = fan(mid, top, [gx, ux]);
    const gb = matrix(gx, start, 'gate', t('gate projection'), opt);
    const ub = matrix(ux, start, 'up', t('up projection'), { ...opt, left: true });
    wire([[gx, gb], [gx, gb + 18]], { label: out('gate') });
    const r = pill(gx, gb + 20, act, 'o-nl', t('activation, element by element; no parameters'), 'act');
    const m = r + 16;
    wire([[gx, r], [gx, m], [mid - 10, m]]);
    wire([[ux, ub], [ux, m], [mid + 10, m]], { label: out('up'), lx: ux - 6, ly: m - 6, anchor: 'end' });
    circle(mid, m, '⊙', `${t('element-wise product')} ${act}(gate) ⊙ up: ${outBoth('glu')}\n${t('this gate makes it {name}', { name: mlpName(a) })}`, 'glu');
    wire([[mid, m + 9], [mid, m + 30]], { label: out('glu') });
    return matrix(mid, m + 32, 'down', t('down projection'), opt);
  };
  const chain = (ff) => `${show(d)} → ${show(ff)} → ${show(d)}`;
  const chainTip = (ff) => `${mlpName(a)} ${symShape('s', d)} → ${symShape('s', ff)} → ${symShape('s', d)}`;

  // When every layer has it, it is always drawn in full; next to experts it is a group that opens on click.
  const dense = (top) => {
    if (step('up').group !== 'mlp') return { x: CX, y: mlp(top, [150, 412, CX]) };
    const gt = top + 14;
    const gx = 68;
    const gw = 396;
    const ff = size('up');
    wire([[CX, top], [CX, gt + 30]], { arrow: !open.has('mlp') });
    const r = open.has('mlp') ? mlp(gt + 30, [140, 420, CX])
      : summary(gx + 12, gt + 32, gw - 24, chain(ff), 'mlp', chainTip(ff).replace(' ', ': '));
    group(gx, gt, gw, r + 10 - gt, mlpName(a), t('dense MLP'), { key: 'mlp', depth: 1, slot: C.mlp, repeats: false });
    if (open.has('mlp')) line(`M${CX} ${r} V${r + 10}`);
    return { x: CX, y: r + 10 };
  };

  const experts = (top) => {
    const [SH, RX, bx, bw] = [76, 124, 220, 244];
    const EX = bx + bw / 2;
    const ffe = size('up');
    const start = fan(CX, top, a.S > 0 ? [SH, RX, EX] : [RX, EX], [SH, EX]);
    let r = matrix(RX, start, 'router', t('router: one score per expert'), { room: 60 });
    wire([[RX, r], [RX, r + 18]], { label: out('router') });
    const { fn } = step('score');
    r = pill(RX, r + 20, fn, 'o-nl', t('router scores of the E experts, for every token'), 'score');
    wire([[RX, r], [RX, r + 10]]);
    r = pill(RX, r + 12, `${a.router_bias ? '+ b, ' : ''}top-${sym ? 'k' : a.k}`, '', `${t('keeps the k = {k} best of E = {E} experts for every token; the others do not run', { k: a.k, E: a.E })}${fn === 'sigmoid' ? `\n${t('a bias per expert is added to the scores only for this choice')}` : ''}${a.router_bias ? `: E = ${fmtNum(a.E)} ${t('parameters')}\n${t('some models, such as DeepSeek-V3, first narrow the choice to a few groups of experts')}` : ''}`, 'topk', a.router_bias ? C.moe : undefined);
    const route = r - 10;
    const et = start + 6;
    line(`M${EX} ${start - 2} V${et}`);
    wire([[RX + (a.router_bias ? 44 : 32), route], [bx, route]], { cls: 'o-w o-dash', label: t('expert ids'), lx: bx - 4, anchor: 'end', ly: route - (a.router_bias ? 14 : 5), tip: t('which experts run for each token') });
    const times = t('in each of the E = {E} experts', { E: a.E });
    let eb;
    if (open.has('exp')) {
      const m = mlp(et + 28, [bx + 36, bx + bw - 34, EX], { room: 64, times });
      line(`M${EX} ${et} V${et + 28} M${EX} ${m} V${m + 10}`);
      eb = m + 10;
    } else {
      wire([[EX, et], [EX, et + 30]]);
      let gy = et + 34;
      if (a.E <= 512) {
        const cell = a.E > 128 ? 8 : 11;
        const cols = Math.floor((bw - 32) / cell);
        // An example choice of k experts, scattered (golden-ratio steps) and always distinct.
        const on = new Set();
        for (let i = 1; on.size < a.k; i++) {
          let e = Math.floor(((i * 0.618034) % 1) * a.E);
          while (on.has(e)) e = (e + 1) % a.E;
          on.add(e);
        }
        const cells = Array.from({ length: a.E }, (_, e) => `<rect x="${bx + 16 + (e % cols) * cell}" y="${gy + Math.floor(e / cols) * cell}" width="${cell - 2.5}" height="${cell - 2.5}" rx="1.5" class="o-cell${on.has(e) ? ' on' : ''}"/>`).join('');
        const rows = Math.ceil(a.E / cols);
        wires.push(`<g class="o-click" data-toggle="exp"${tipA(`${t('{E} experts, {k} active per token (filled)', { E: a.E, k: a.k })}\n${t('each')}: ${chainTip(ffe)}`)}><rect x="${bx + 12}" y="${gy - 2}" width="${bw - 24}" height="${rows * cell + 4}" fill="transparent"/>${cells}</g>`);
        gy += rows * cell;
      }
      text(bx + 16, gy + 13, `${mlpName(a)}: ${chain(ffe)}`, 'o-mono');
      eb = gy + 22;
    }
    eb = Math.max(eb, route + 16);
    if (!open.has('exp')) markGroup('exp', [bx, et + 26, bx + bw, eb]);
    group(bx, et, bw, eb - et, sym ? `k = ${a.k} / E = ${a.E}` : `${a.k} / ${a.E}`, t('experts'), { key: 'exp', depth: 1, slot: C.moe });
    const sum = eb + 34;
    wire([[EX, eb], [EX, sum - 9]], { label: `${sym ? 'k' : a.k} × ${out('down')}`, ly: eb + 18, tip: t('one output from every active expert') });
    wire([[RX, r], [RX, sum], [EX - 10, sum]], { label: out('topk'), lx: RX + 6, ly: sum - 6, tip: `${t('router weights of the active experts')}\n${t('most models first rescale them to sum to 1')}` });
    circle(EX, sum, 'Σ', `${t('sum of the active experts, weighted by the router')}: ${outBoth('sum')}`, 'sum');
    let end = sum + 9;
    if (a.S > 0) {
      const ffs = step('shared').w.size;
      const st = sum + 18;
      wire([[SH, start - 2], [SH, st]], { arrow: false });
      mark(st, 'shared', [66, st, 272, st + 48]);
      const sb = st + 30;
      wires.push(`<g${tipA(`${t('shared experts, active for every token: {S}', a)}\n${t('each')}: ${chainTip(ffs)}`)}><rect x="68" y="${st + 24}" width="196" height="20" fill="transparent"/><text x="80" y="${sb + 8}" class="o-mono">${rich(`${mlpName(a)}: ${chain(ffs)}`)}</text></g>`);
      group(66, st, 206, 48, count('S', a.S), t('shared experts'), { depth: 1, slot: C.moe, repeats: a.S > 1 });
      const j = st + 24;
      wire([[272, j], [EX - 10, j]]);
      wire([[EX, end], [EX, j - 9]], { label: out('sum') });
      circle(EX, j, '+', `${t('element-wise sum')}: ${outBoth('plus')}`, 'plus');
      end = Math.max(j + 9, st + 48 + (a.S > 1 ? 6 : 0));
      if (end > j + 9) line(`M${EX} ${j + 9} V${end}`);
    }
    return { x: EX, y: end };
  };

  // ---------- the block: every stage in turn, alternating kinds of layer one under the other ----------

  // How each part of forwardPass is drawn, and what it is called. A new part needs one entry here.
  const mixer = { what: t('attention'), title: t('attention'), before: t('before attention'), after: t('after attention') };
  const ffn = { before: t('before the MLP'), after: t('after the MLP') };
  const PARTS = {
    attention: { ...mixer, draw: standard },
    mla: { ...mixer, draw: latent },
    conv: { what: t('short conv'), title: t('short conv'), before: t('before short conv'), after: t('after short conv'), draw: conv },
    dense: { ...ffn, what: 'MLP', title: t('dense MLP'), draw: dense },
    moe: { ...ffn, what: 'MoE', title: 'MoE', draw: experts },
  };
  pass.stages.forEach((kinds, i) => {
    if (kinds.length === 1) { (kinds[0].part === 'parallel' ? parallel : sublayer)(kinds[0]); return; }
    if (pass.stages[i - 1]?.length > 1) y += 6;
    kinds.forEach((kind, j) => {
      if (j) { text(CX, y + 2, t('or, depending on the layer'), 'o-muted', 'middle'); y += 12; }
      framed(kind);
    });
  });

  group(12, blockTop, W - 12 - 10, y - blockTop, count('L', a.L), t(a.parallel ? 'blocks, attention and MLP in parallel' : 'transformer blocks'), { depth: 0, x0: 42 });
  back.push([0.5, `<path d="M${SX} ${blockTop + 30} V${y}" class="o-stream"/>`]);

  // ---------- head ----------

  use('head', pass.head);
  wire([[SX, y], [SX, y + 14], [CX, y + 14], [CX, y + 28]], { cls: 'o-stream', arrow: false, tip: `x ${outBoth('x')}` });
  y = norm(CX, y + 28, t('Final {norm}', { norm: normName }), t('after the last block'), 'final_norm');
  wire([[CX, y], [CX, y + 18]], { label: out('final_norm') });
  y = matrix(CX, y + 20, 'head', a.tie ? t('LM head (tied to the embedding)') : 'LM head');
  wire([[CX, y], [CX, y + 18]], { label: out('head'), tip: `logits ${outBoth('head')}` });
  if (a.scaling === 'caps') {
    y = pill(CX, y + 20, 'soft cap', '', `${t('soft cap: keeps the scores between −{c} and {c}', { c: CAP.logits })}: ${CAP.logits} · tanh(x / ${CAP.logits})`, 'logit_cap');
    wire([[CX, y], [CX, y + 18]]);
  }
  if (a.scaling === 'logits') {
    y = pill(CX, y + 20, '× logit_scale', '', t('logits are multiplied by a constant, logit_scale in the config'), 'logit_scale');
    wire([[CX, y], [CX, y + 18]]);
  }
  y = pill(CX, y + 20, 'softmax', 'o-nl', t('probability of every token in the vocabulary; when generating, only the last position is used'), 'probs');
  wire([[CX, y], [CX, y + 14]]);
  text(CX, y + 27, t('next token'), 'o-strong', 'middle');
  y += 38;

  // ---------- multi-token prediction ----------

  if (pass.mtp.length) {
    use('mtp', pass.mtp);
    const gx = 68;
    const gw = 396;
    const top = y + 4;
    const tip = t('predicts a token further ahead; training and speculative decoding only');
    if (!open.has('mtp')) {
      y = summary(gx + 12, top + 32, gw - 24, t('one more block each, fed x and the next token'), 'mtp', tip) + 10;
    } else {
      const [LX, RX] = [160, 380];
      text(LX, top + 42, `x ${out('x')}`, 'o-mono', 'middle');
      text(RX, top + 42, `${t('next token ids')} ${out('next_ids')}`, 'o-mono', 'middle');
      wire([[RX, top + 47], [RX, top + 60]], { id: 'next_ids' });
      const eb = matrix(RX, top + 62, 'emb', t('its own copy of the token embedding'), { op: gather, room: 60 });
      wire([[RX, eb], [RX, eb + 18]], { label: out('emb') });
      wire([[LX, top + 47], [LX, eb + 18]]);
      norm(LX, eb + 20, normName, 'MTP', 'x_norm');
      let r = norm(RX, eb + 20, normName, 'MTP', 'emb_norm');
      const j = r + 18;
      wire([[LX, r], [LX, j], [CX - 11, j]]);
      wire([[RX, r], [RX, j], [CX + 11, j]]);
      circle(CX, j, '‖', `${t('concat')}: ${outBoth('join')}`, 'join');
      wire([[CX, j + 9], [CX, j + 27]], { label: out('join') });
      r = matrix(CX, j + 29, 'proj', t('projection back to the hidden size'), { room: 130 });
      wire([[CX, r], [CX, r + 18]], { label: out('proj') });
      r = pill(CX, r + 20, t('one transformer block, as above'), '', t('its attention, MLP or MoE, and norms count as MTP parameters'), 'block');
      wire([[CX, r], [CX, r + 10]]);
      r = norm(CX, r + 12, normName, 'MTP', 'norm');
      wire([[CX, r], [CX, r + 10]]);
      y = matrix(CX, r + 12, 'head', t('its own copy of the LM head'), { room: 130 }) + 12;
    }
    group(gx, top, gw, y - top, count('n_mtp', a.n_mtp), t('multi-token prediction (MTP)'), { key: 'mtp', depth: 1, slot: C.mtp });
    y += 10;
  }

  const body = [...back.sort((p, q) => p[0] - q[0]).map((b) => b[1]), ...wires, ...over].join('');
  return {
    svg: `<svg class="ops" viewBox="0 0 ${W} ${y}" width="${W}" height="${y}" role="group" aria-label="${esc(t('Operation graph of {name}', { name: a.name }))}">${body}</svg>`,
    drawn,
  };
}

// Groups this architecture has, so "Open all" knows when everything is open.
export const groupsOf = (a) => {
  const { input, stages, head, mtp } = forwardPass(a);
  const has = new Set([input, ...stages.flat().map((k) => k.steps), head, mtp].flat().map((s) => s.group));
  return GROUPS.filter((g) => has.has(g));
};
