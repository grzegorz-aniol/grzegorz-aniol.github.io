// Operation graph (SVG): the operations of one forward pass in order, with the shape on every wire.
// Color means learned weights, in the component colors of the parameter bars; steps without weights are
// neutral. Memory kept between tokens (KV cache, conv state) is drawn as a cylinder in the color it has
// in the inference-memory bar.
//
// opGraph(arch, opts) returns { svg, weights }. `weights` lists the parameters of every weight drawn
// (component, count per layer or per model), so a test can compare them with the engine's rows.

import { t } from './i18n.js';
import { fmtNum } from './expr.js';
import { mlpName, normSlots, CAP } from './engine.js';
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

// A dimension: its symbol and its value.
const dim = (s, v) => ({ s, v });

export function opGraph(a, { sym = true, open = new Set(), kvTok = null } = {}) {
  const W = 500;
  const SX = 40; // residual stream
  const CX = 290; // center of every branch
  const wires = [];
  const back = []; // [depth, svg]: frames of groups, outer ones first
  const over = []; // group headers, above the wires
  const weights = [];
  let y = 8;

  const show = (x) => (sym ? x.s : fmtNum(x.v));
  const shape = (...xs) => `[${xs.map((x) => (typeof x === 'string' ? x : show(x))).join(', ')}]`;
  const symShape = (...xs) => `[${xs.map((x) => (typeof x === 'string' ? x : x.s)).join(', ')}]`;
  const numShape = (...xs) => `[${xs.map((x) => (typeof x === 'string' ? x : fmtNum(x.v))).join(', ')}]`;
  // Tooltips give both forms, whatever the labels show.
  const both = (...xs) => (xs.some((x) => typeof x !== 'string') ? `${symShape(...xs)} = ${numShape(...xs)}` : symShape(...xs));
  const tipA = (s) => (s ? ` data-tip="${esc(s)}"` : '');
  const count = (symbol, value) => (sym ? `× ${symbol} = ${fmtNum(value)}` : `× ${fmtNum(value)}`);

  const d = dim('d', a.d);
  const V = dim('V', a.V);
  const rms = a.norm === 'rmsnorm';
  const normName = rms ? 'RMSNorm' : 'LayerNorm';
  const act = { silu: 'SiLU', gelu: 'GELU', relu: 'ReLU' }[a.act];
  const at = normSlots(a);
  const L_att = a.L - a.L_conv;
  const weigh = (slot, params, scope = 'layer') => weights.push({ slot, params, scope });

  // ---------- drawing primitives ----------

  const text = (x, yy, s, cls = '', anchor = 'start') => wires.push(`<text x="${x}" y="${yy}" class="${cls}" text-anchor="${anchor}">${rich(s)}</text>`);
  // A wire through points. `label` is a shape, placed right of the last segment unless told otherwise.
  const wire = (pts, { label, lx, ly, anchor = 'start', tip, cls = 'o-w', arrow = true } = {}) => {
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
  const pill = (cx, top, s, kind, tip, slot) => {
    const w = Math.max(40, width(s, SANS) + 18);
    const style = slot ? ` style="fill:color-mix(in srgb, var(--c${slot}) 30%, var(--panel));stroke:var(--c${slot})"` : '';
    wires.push(`<g class="o-hov"${tipA(tip)}><rect x="${cx - w / 2}" y="${top}" width="${w}" height="20" rx="10" class="o-pill ${kind}"${style}/><text x="${cx}" y="${top + 14}" text-anchor="middle">${rich(s)}</text></g>`);
    return top + 20;
  };
  const circle = (cx, cy, s, tip) => wires.push(`<g class="o-hov"${tipA(tip)}><circle cx="${cx}" cy="${cy}" r="9" class="o-circ"/><text x="${cx}" y="${cy + 4.5}" class="o-op" text-anchor="middle">${s}</text></g>`);
  // Glyph sides follow the matrix: height = input size, width = output size, on a log scale.
  const side = (n) => clamp(6 + 6 * Math.log2(n / 128), 8, 50);
  // A learned weight matrix, its label on one side (in two lines when `room` is too small for one).
  const matrix = (cx, top, name, rin, cout, slot, what, { bias = false, dashed = false, left = false, room = 200, op, times = '', k = 1, scope, record = true } = {}) => {
    const w = side(cout.v);
    const h = side(rin.v);
    const x = cx - w / 2;
    const n = rin.v * cout.v;
    if (record) weigh(slot, k * (n + (bias ? cout.v : 0)), scope);
    const tip = [what, op ?? `${symShape('s', rin)} × ${symShape(rin, cout)} → ${symShape('s', cout)}`,
      record ? `${rin.s} × ${cout.s} = ${fmtNum(rin.v)} × ${fmtNum(cout.v)} = ${fmtNum(n)} ${t('parameters')}${bias ? ` + ${fmtNum(cout.v)} (${t('bias')})` : ''}` : t('no parameters of its own'),
      times].filter(Boolean).join('\n');
    const grid = [1, 2, 3].map((i) => `<path d="M${x} ${top + (h * i) / 4} h${w}" class="o-grid" style="stroke:var(--c${slot})"/>`).join('');
    const tx = left ? x - 6 : x + w + 6;
    const an = left ? 'end' : 'start';
    const full = `${show(rin)} × ${show(cout)}`;
    const dims = width(full, MONO) > room ? [`${show(rin)} ×`, show(cout)] : [full];
    const ty = top + h / 2 + (dims.length === 1 ? -1 : -7);
    const labels = [`<text x="${tx}" y="${ty}" class="o-strong" text-anchor="${an}">${rich(name + (bias ? ' + b' : ''))}</text>`,
      ...dims.map((s, i) => `<text x="${tx}" y="${ty + 12 * (i + 1)}" class="o-mono" text-anchor="${an}">${rich(s)}</text>`)];
    wires.push(`<g class="o-hov"${tipA(tip)}><rect x="${x}" y="${top}" width="${w}" height="${h}" rx="2" class="o-mat${dashed ? ' o-dash' : ''}" style="fill:color-mix(in srgb, var(--c${slot}) 36%, var(--panel));stroke:var(--c${slot})"/>${grid}${labels.join('')}</g>`);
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
  const summary = (x, top, w, s, key, tip) => {
    wires.push(`<g class="o-hov o-click" data-toggle="${key}"${tipA(tip)}><rect x="${x}" y="${top}" width="${w}" height="26" rx="8" class="o-pill"/><text x="${x + w / 2}" y="${top + 17}" text-anchor="middle">${rich(s)}</text></g>`);
    return top + 26;
  };
  // Memory kept between tokens.
  const store = (x, top, w, cx, name, size, slot, tip) => {
    const h = 36;
    wires.push(`<g class="o-hov"${tipA(tip)}><path d="M${x} ${top + 5} a${w / 2} 5 0 0 1 ${w} 0 v${h - 10} a${w / 2} 5 0 0 1 ${-w} 0 z" class="o-store" style="stroke:var(--c${slot})"/><path d="M${x} ${top + 5} a${w / 2} 5 0 0 0 ${w} 0" class="o-store-l" style="stroke:var(--c${slot})"/><text x="${cx}" y="${top + 20}" text-anchor="middle" class="o-strong">${rich(name)}</text><text x="${cx}" y="${top + 31}" text-anchor="middle" class="o-mono">${rich(size)}</text></g>`);
    return top + h;
  };
  const norm = (cx, top, s, where, size, { slot = C.norm, record = true, scope } = {}) => {
    // Norms inside attention (QK-norm, MLA latents) have a weight only, as the engine counts them.
    const one = rms || slot === C.attn;
    const n = one ? size.v : 2 * size.v;
    if (record) weigh(slot, n, scope);
    const f = one ? 'x / rms(x) · γ' : '(x − mean(x)) / std(x) · γ + β';
    return pill(cx, top, s, 'o-norm', `${one ? 'RMSNorm' : 'LayerNorm'} (${where}): ${f}\n${one ? '' : '2 · '}${size.s} = ${fmtNum(n)} ${t('parameters')}`, slot);
  };

  // ---------- input ----------

  const ids = t('token ids');
  text(CX, y + 11, ids, 'o-strong', 'middle');
  y += 16;
  const learned = a.pos === 'learned';
  if (learned) text(128, y - 5, t('positions'), 'o-strong', 'middle');
  wire([[CX, y], [CX, y + 18]], { label: '[s]', tip: t('one id per token; s = tokens in the sequence (batch left out)') });
  const gather = t('each token id picks one row: a lookup, not a multiplication');
  let bottom = matrix(CX, y + 20, 'W_emb', V, d, C.emb, t('Token embedding'), { op: gather, scope: 'model' });
  if (learned) {
    const P = dim('P', a.P);
    wire([[128, y], [128, y + 18]], { label: '[s]' });
    const pb = matrix(128, y + 20, 'W_pos', P, d, C.pos, t('Position embedding (learned)'), { op: t('each position picks one row: a lookup, not a multiplication'), scope: 'model' });
    const sum = Math.max(bottom, pb) + 20;
    wire([[CX, bottom], [CX, sum - 10]], { label: shape('s', d) });
    wire([[128, pb], [128, sum], [CX - 10, sum]], { label: shape('s', d), lx: 134, ly: sum - 5 });
    circle(CX, sum, '+', `${t('element-wise sum')}: ${both('s', d)}`);
    bottom = sum + 9;
  } else {
    text(CX - side(d.v) / 2 - 7, y + 20 + side(V.v) / 2 + 3, t('pick rows'), 'o-muted', 'end');
  }
  if (a.scaling !== 'none') {
    wire([[CX, bottom], [CX, bottom + 18]], { label: shape('s', d) });
    bottom = pill(CX, bottom + 20, sym ? '× √d' : `× √${fmtNum(a.d)}`, '', `${t('the embedding is multiplied by a constant')}: √d = √${fmtNum(a.d)}`);
  }
  const blockTop = bottom + 26;
  wire([[CX, bottom], [CX, bottom + 12], [SX, bottom + 12], [SX, blockTop + 34]], {
    cls: 'o-stream', arrow: false, label: `x ${shape('s', d)}`, lx: SX + 8, ly: bottom + 7,
    tip: `${t('Residual stream: one vector per token. Every sublayer reads it and adds its output back.')}\nx ${both('s', d)}`,
  });
  y = blockTop + 34;

  // ---------- one sublayer: leaves the stream, optional norms, the operations, back through + ----------

  const sublayer = ({ pre, post, what, where, record = true, draw }) => {
    wire([[SX, y], [CX, y], [CX, y + 14]], { tip: `${t('the stream is read by: {what}', { what })}\nx ${both('s', d)}`, arrow: pre });
    y += 14;
    if (pre) y = norm(CX, y, normName, t(where[0]), d, { record });
    const out = draw(y); // { x, y }: where the result leaves
    y = out.y;
    if (post) {
      wire([[out.x, y], [out.x, y + 18]], { label: shape('s', d) });
      y = norm(out.x, y + 20, normName, t(where[1]), d, { record });
    }
    const plus = y + 22;
    wire([[out.x, y], [out.x, plus], [SX + 10, plus]], { label: shape('s', d), lx: out.x + 6, ly: y + 14, tip: `${t('output of: {what}', { what })}\n${both('s', d)}` });
    circle(SX, plus, '+', `${t('Residual add')}: x ← x + ${what}(x)\n${both('s', d)}`);
    y = plus + 22;
  };
  // One of two kinds of layer: the whole sublayer in its own frame, labelled with its share of the layers.
  const kind = (symbol, n, title, fn) => {
    const top = y;
    y += 32;
    fn();
    group(56, top, W - 56 - 16, y - 34 - top + 24, sym ? `${symbol} = ${fmtNum(n)} / ${fmtNum(a.L)}` : `${fmtNum(n)} / ${fmtNum(a.L)}`, `${t('layers')}: ${title}`, { depth: 0.6, repeats: false });
    y += 2;
  };
  const orLine = () => { text(CX, y + 2, t('or, depending on the layer'), 'o-muted', 'middle'); y += 12; };

  // ---------- attention ----------

  // Scores, softmax and the weighted sum, per head. Lanes bring Q, K and V in at (x, from).
  const core = ({ QX, KX, VX, from, dq, dv, type }) => {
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
        `${t('scaled dot-product attention, in every head')}\nQ_h·${named('K')}ᵀ: ${symShape('s', dq)} × ${symShape(dq, 's')} → [s, s]${caps ? `\n${capTip}` : ''}\n${maskTip}\n${softTip}\n· ${named('V')}: [s, s] × ${symShape('s', dv)} → ${symShape('s', dv)}`);
      let end = b + 10;
      if (swa) { text(gx + gw / 2, b + 13, t('mask: last {W} tokens in {n} of {L} layers', { W: swa[0], n: swa[1], L: fmtNum(a.L) }), 'o-mono', 'middle'); end += 12; }
      group(gx, top, gw, end - top, ...head, { key: 'core', slot: C.attn, x0: QX + 10 - gx });
      return { x: CX, y: end };
    }
    const ix = gx + 10;
    const iw = 174;
    const QH = per ? ix + iw / 2 : 128;
    let r = top + (per ? 92 : 66);
    wire([[QX, from], [QX, top + 33], [QH, top + 33], [QH, r - 10]], { label: `Q_h ${shape('s', dq)}`, lx: QH + 6, ly: r - 17, tip: `${t('one query head')}: ${both('s', dq)}` });
    const shared = per ? t('shared by the query heads of the group') : type === 'mqa' ? t('shared by all query heads') : t('one head');
    wire([[KX, from], [KX, r], [QH + 11, r]], { label: `${named('K')}ᵀ ${shape(dq, 's')}`, lx: KX + 6, ly: r - 3, tip: `${named('K')} ${both('s', dq)}, ${shared}` });
    circle(QH, r, '×', `Q_h·${named('K')}ᵀ: ${symShape('s', dq)} × ${symShape(dq, 's')} → [s, s]\n${t('score of every query token against every key token')}`);
    wire([[QH, r + 9], [QH, r + 26]], { label: '[s, s]', tip: t('attention scores of one head: grow with the square of the sequence') });
    r = pill(QH, r + 28, `÷ ${root}`, '', `${t('scaling, so the softmax does not saturate')}: √${fmtNum(div.v)}${a.attn === 'mla' ? `\n${t('YaRN models also multiply the scores by a constant, not drawn here')}` : ''}`);
    wire([[QH, r], [QH, r + 10]]);
    if (caps) {
      r = pill(QH, r + 12, 'soft cap', '', capTip);
      wire([[QH, r], [QH, r + 10]]);
    }
    if (swa) {
      text(264, r + 22, t('last {W} tokens', { W: swa[0] }), 'o-mono');
      text(264, r + 34, t('in {n} of {L} layers', sym ? { n: 'L_swa', L: 'L' } : { n: swa[1], L: fmtNum(a.L) }), 'o-mono');
    }
    r = pill(QH, r + 12, t('+ causal mask'), '', maskTip);
    wire([[QH, r], [QH, r + 10]]);
    r = pill(QH, r + 12, 'softmax', 'o-nl', softTip);
    wire([[QH, r], [QH, r + 18]], { label: '[s, s]', tip: t('attention weights of one head') });
    r += 28;
    wire([[VX, from], [VX, r], [QH + 11, r]], { label: `${named('V')} ${shape('s', dv)}`, lx: VX + 6, ly: r - 3, tip: `${named('V')} ${both('s', dv)}, ${shared}` });
    circle(QH, r, '×', `${t('weighted sum of the values')}: [s, s] × ${symShape('s', dv)} → ${symShape('s', dv)}`);
    wire([[QH, r + 9], [QH, r + 28]], { label: shape('s', dv), tip: `${t('output of one head')}: ${both('s', dv)}`, arrow: !per });
    r += 30;
    if (per) {
      group(ix, top + 40, iw, r + 2 - top - 40, `× ${sym ? per.s : perText}`, t('query heads'), { depth: 2, slot: C.attn });
      const g = dim(`n_q/n_kv·${dq.s}`, Math.round(per.v * dq.v));
      r += 2;
      wire([[QH, r], [QH, r + 34]], { label: shape('s', g), ly: r + 30, tip: `${t('output of one group')}: ${both('s', g)}` });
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
  const project = (o, outDim) => {
    const yy = o.y + 14;
    text(CX + 6, yy + 4, t('concat'), 'o-muted');
    wire([[o.x, o.y], [o.x, yy - 6], [CX, yy - 6], [CX, yy + 22]], { label: shape('s', outDim), lx: CX + 6, ly: yy + 17, tip: `${t('all heads side by side')}: ${both('s', outDim)}` });
    return { x: CX, y: matrix(CX, yy + 24, 'W_o', outDim, d, C.attn, t('output projection'), { bias: a.o_bias }) };
  };

  const standard = (top) => {
    const [QX, KX, VX] = [128, 260, 386];
    const dh = dim('d_h', a.d_h);
    const q = dim('n_q·d_h', a.n_q * a.d_h);
    const kv = dim('n_kv·d_h', a.n_kv * a.d_h);
    const start = fan(CX, top, [QX, KX, VX]);
    const opt = { bias: a.qkv_bias, room: 84 };
    const ends = [matrix(QX, start, 'W_q', d, q, C.attn, t('Q projection'), opt), matrix(KX, start, 'W_k', d, kv, C.attn, t('K projection'), opt), matrix(VX, start, 'W_v', d, kv, C.attn, t('V projection'), opt)];
    let yy = Math.max(...ends);
    const steps = [];
    if (a.qk_norm !== 'none') {
      const per = a.qk_norm === 'per_head';
      steps.push((x, s) => norm(x, s, t(per ? 'norm per head' : 'norm'), 'QK-norm', per ? dh : x === QX ? q : kv, { slot: C.attn }));
    }
    if (a.pos === 'rope') steps.push((x, s) => {
      if (a.L_norope > 0) text(x + 32, s + 14, `${L_att - a.L_norope} / ${L_att}`, 'o-mono');
      return pill(x, s, 'RoPE', '', `${t('RoPE: rotates Q and K by an angle that grows with the position; no parameters')}${a.L_norope > 0 ? `\n${t('only in {n} of {L} attention layers; the others skip it', { n: L_att - a.L_norope, L: L_att })}` : ''}`);
    });
    const drop = yy + 18;
    wire([[QX, yy], [QX, drop]], { label: shape('s', q), tip: `Q ${both('s', q)}: n_q = ${a.n_q}, d_h = ${a.d_h}`, arrow: steps.length > 0 });
    wire([[KX, yy], [KX, drop]], { label: shape('s', kv), tip: `K ${both('s', kv)}: n_kv = ${a.n_kv}, d_h = ${a.d_h}`, arrow: steps.length > 0 });
    wire([[VX, yy], [VX, drop]], { label: shape('s', kv), tip: `V ${both('s', kv)}: n_kv = ${a.n_kv}, d_h = ${a.d_h}`, arrow: false });
    yy = drop;
    steps.forEach((step, i) => {
      if (i) { for (const x of [QX, KX]) wire([[x, yy], [x, yy + 10]]); yy += 10; }
      step(QX, yy + 2);
      yy = step(KX, yy + 2);
    });
    // K (already rotated) and V go through the KV cache.
    const cache = yy + 12;
    line(`M${VX} ${drop} V${cache}`);
    for (const x of [KX, VX]) wire([[x, yy], [x, cache]]);
    const end = store(KX - 26, cache + 1, VX - KX + 52, (KX + VX) / 2, 'KV cache', sym ? '2·n_kv·d_h' : fmtNum(2 * kv.v), MEM.kv, kvTip('2 · n_kv · d_h', 2 * kv.v));
    line(`M${QX} ${yy} V${end}`);
    const type = a.n_kv === a.n_q ? 'mha' : a.n_kv === 1 ? 'mqa' : 'gqa';
    return project(core({ QX, KX, VX, from: end, dq: dh, dv: dh, type }), q);
  };

  // MLA: K and V come from one compressed latent, which is what the cache keeps.
  const latent = (top) => {
    const [QX, KX, VX] = [116, 262, 392];
    const dq = dim('d_nope+d_rope', a.d_nope + a.d_rope);
    const dv = dim('d_v', a.d_v);
    const q = dim('n_q·(d_nope+d_rope)', a.n_q * dq.v);
    const ql = dim('q_lora', a.q_lora);
    const kl = dim('kv_lora', a.kv_lora);
    const dr = dim('d_rope', a.d_rope);
    const down = dim('kv_lora+d_rope', a.kv_lora + a.d_rope);
    const up = dim('n_q·(d_nope+d_v)', a.n_q * (a.d_nope + a.d_v));
    const DX = 327; // KV compression, between its two outputs
    const start = fan(CX, top, [QX, DX]);
    const qb = a.q_lora ? matrix(QX, start, 'W_q_a', d, ql, C.attn, t('Q compression'), { room: 90 }) : matrix(QX, start, 'W_q', d, q, C.attn, t('Q projection'), { room: 90 });
    const kb = matrix(DX, start, 'W_kv_a', d, down, C.attn, t('KV compression: the latent and one RoPE key shared by all heads'), { room: 120 });
    const split = kb + 10;
    line(`M${DX} ${kb} V${split} M${KX} ${split} H${VX}`);
    const row = split + 24;
    wire([[KX, split], [KX, row]], { label: shape('s', dr), tip: `${t('RoPE part of the key, shared by all heads')}: ${both('s', dr)}`, ly: split + 15 });
    wire([[VX, split], [VX, row]], { label: shape('s', kl), tip: `${t('compressed latent of K and V')}: ${both('s', kl)}`, ly: split + 15 });
    const ropeTip = t('RoPE: rotates Q and K by an angle that grows with the position; no parameters');
    const rope = a.pos === 'rope';
    const r1 = row + 22;
    if (rope) pill(KX, row + 2, 'RoPE', '', ropeTip); else line(`M${KX} ${row} V${r1}`);
    norm(VX, row + 2, 'RMSNorm', 'kv_lora', kl, { slot: C.attn });
    const cache = r1 + 12;
    wire([[KX, r1], [KX, cache]]);
    wire([[VX, r1], [VX, cache]]);
    const cw = a.kv_lora + a.d_rope;
    const c1 = store(KX - 26, cache + 1, VX - KX + 52, DX, 'KV cache', sym ? 'kv_lora+d_rope' : fmtNum(cw), MEM.kv,
      `${kvTip('kv_lora + d_rope', cw)}\n${t('MLA keeps the latent instead of K and V')}`);
    // Decompression: K without RoPE and V for every head.
    wire([[VX, c1], [VX, c1 + 12]]);
    const ub = matrix(VX, c1 + 14, 'W_kv_b', kl, up, C.attn, t('from the latent to K and V of every head'), { room: 60, left: true });
    const join = ub + 34;
    const kn = dim('n_q·d_nope', a.n_q * a.d_nope);
    const vn = dim('n_q·d_v', a.n_q * a.d_v);
    line(`M${VX} ${ub} V${join}`);
    wire([[VX, join], [KX + 11, join]], { label: shape('s', kn), lx: VX - 6, anchor: 'end', ly: join - 5, tip: `${t('part of K without RoPE')}: ${both('s', kn)}` });
    wire([[KX, c1], [KX, join - 10]], { tip: `${t('RoPE part of the key, shared by all heads')}: ${both('s', dr)}` });
    circle(KX, join, '‖', `${t('concat in every head')}: d_nope + d_rope = ${a.d_nope} + ${a.d_rope} = ${dq.v}`);
    const end = join + 26;
    line(`M${KX} ${join + 9} V${end}`);
    wire([[VX, join], [VX, end]], { label: shape('s', vn), ly: join + 17, tip: `V ${both('s', vn)}`, arrow: false });
    // The Q lane, spread over the same height.
    let qy = qb;
    if (a.q_lora) {
      wire([[QX, qy], [QX, qy + 18]], { label: shape('s', ql), tip: both('s', ql) });
      qy = norm(QX, qy + 20, 'RMSNorm', 'q_lora', ql, { slot: C.attn });
      wire([[QX, qy], [QX, qy + 10]]);
      qy = matrix(QX, qy + 12, 'W_q_b', ql, q, C.attn, t('from the compressed Q to every head'), { room: 60 });
    }
    const turn = Math.max(qy + 26, join - 12);
    wire([[QX, qy], [QX, turn]], { label: shape('s', q), ly: qy + 16, tip: `Q ${both('s', q)}` });
    const ry = turn + 22;
    if (!rope) line(`M${QX} ${turn} V${ry}`);
    else pill(QX, turn + 2, 'RoPE (d_rope)', '', `${ropeTip}\n${t('only on the last d_rope values of each head')}`);
    const from = Math.max(end, ry);
    line(`M${QX} ${ry} V${from} M${KX} ${end} V${from} M${VX} ${end} V${from}`);
    return project(core({ QX, KX, VX, from, dq, dv, type: 'mha' }), vn);
  };

  const attention = (record) => sublayer({ pre: at.preAttn, post: at.postAttn, what: t('attention'), where: ['before attention', 'after attention'], record, draw: a.attn === 'mla' ? latent : standard });

  // ---------- short convolution (LFM2) ----------

  const conv = () => sublayer({
    pre: at.preAttn, post: at.postAttn, what: t('short conv'), where: ['before short conv', 'after short conv'], draw: (top) => {
      const d3 = dim('3·d', 3 * a.d);
      const k = dim('k_conv', a.k_conv);
      const gx = 68;
      const gw = 396;
      const gt = top + 14;
      const head = [sym ? `k_conv = ${fmtNum(a.k_conv)}` : `k = ${fmtNum(a.k_conv)}`, t('gated short convolution')];
      if (!open.has('conv')) {
        weigh(C.conv, 4 * a.d * a.d + a.d * a.k_conv);
        wire([[CX, top], [CX, gt + 30]]);
        const b = summary(gx + 12, gt + 32, gw - 24, `${t('conv')}(B ⊙ X) ⊙ C · W_out`, 'conv',
          t('B, C and X come from one projection; B ⊙ X goes through a depthwise convolution over the last k_conv tokens, then C gates the result'));
        group(gx, gt, gw, b + 10 - gt, ...head, { key: 'conv', depth: 1, slot: C.conv, repeats: false });
        return { x: CX, y: b + 10 };
      }
      wire([[CX, top], [CX, gt + 34]]);
      let r = matrix(CX, gt + 36, 'W_in', d, d3, C.conv, t('input projection to three parts: B, C and X'));
      const [LX, RX] = [130, 400];
      const bus = r + 10;
      line(`M${CX} ${r} V${bus} M${LX} ${bus} H${RX}`);
      const m1 = bus + 40;
      wire([[CX, bus], [CX, m1 - 10]], { label: `B ${shape('s', d)}`, ly: bus + 16 });
      wire([[RX, bus], [RX, m1], [CX + 11, m1]], { label: `X ${shape('s', d)}`, lx: RX + 6, ly: bus + 16 });
      circle(CX, m1, '⊙', `${t('element-wise product')} B ⊙ X: ${both('s', d)}`);
      wire([[CX, m1 + 9], [CX, m1 + 20]]);
      r = store(CX - 62, m1 + 21, 124, CX, t('conv state'), sym ? 'd·k_conv' : fmtNum(a.d * a.k_conv), MEM.state,
        `${t('the last k_conv inputs per channel, per sequence: does not grow with T')}\nd · k_conv = ${fmtNum(a.d * a.k_conv)}`);
      wire([[CX, r], [CX, r + 12]]);
      r = matrix(CX, r + 14, 'W_conv', d, k, C.conv, t('depthwise convolution: each channel mixes its own last k_conv tokens'), { op: `${symShape('s', d)} → ${symShape('s', d)}` });
      const m2 = r + 28;
      wire([[CX, r], [CX, m2 - 10]], { label: shape('s', d) });
      wire([[LX, bus], [LX, m2], [CX - 11, m2]], { label: `C ${shape('s', d)}`, lx: LX + 6, ly: bus + 16 });
      circle(CX, m2, '⊙', `${t('element-wise product')}, C: ${both('s', d)}`);
      wire([[CX, m2 + 9], [CX, m2 + 20]]);
      r = matrix(CX, m2 + 22, 'W_out', d, d, C.conv, t('output projection'));
      group(gx, gt, gw, r + 10 - gt, ...head, { key: 'conv', depth: 1, slot: C.conv, repeats: false });
      line(`M${CX} ${r} V${r + 10}`);
      return { x: CX, y: r + 10 };
    },
  });

  // ---------- MLP and experts ----------

  // The MLP matrices between lanes; returns the bottom of the down projection at `mid`.
  const mlp = (top, [gx, ux, mid], ff, slot, { bias = false, k = 1, room = 200, times } = {}) => {
    const opt = { bias, k, room, times };
    if (a.mlp !== 'gated') {
      wire([[mid, top], [mid, top + 12]]);
      let r = matrix(mid, top + 14, 'W_up', d, ff, slot, t('up projection'), opt);
      wire([[mid, r], [mid, r + 18]], { label: shape('s', ff) });
      r = pill(mid, r + 20, act, 'o-nl', t('activation, element by element; no parameters'));
      wire([[mid, r], [mid, r + 18]], { label: shape('s', ff) });
      return matrix(mid, r + 20, 'W_down', ff, d, slot, t('down projection'), opt);
    }
    const start = fan(mid, top, [gx, ux]);
    const gb = matrix(gx, start, 'W_gate', d, ff, slot, t('gate projection'), opt);
    const ub = matrix(ux, start, 'W_up', d, ff, slot, t('up projection'), { ...opt, left: true });
    wire([[gx, gb], [gx, gb + 18]], { label: shape('s', ff) });
    const r = pill(gx, gb + 20, act, 'o-nl', t('activation, element by element; no parameters'));
    const m = r + 16;
    wire([[gx, r], [gx, m], [mid - 10, m]]);
    wire([[ux, ub], [ux, m], [mid + 10, m]], { label: shape('s', ff), lx: ux - 6, ly: m - 6, anchor: 'end' });
    circle(mid, m, '⊙', `${t('element-wise product')} ${act}(gate) ⊙ up: ${both('s', ff)}\n${t('this gate makes it {name}', { name: mlpName(a) })}`);
    wire([[mid, m + 9], [mid, m + 30]], { label: shape('s', ff) });
    return matrix(mid, m + 32, 'W_down', ff, d, slot, t('down projection'), opt);
  };
  const chain = (ff) => `${show(d)} → ${show(ff)} → ${show(d)}`;

  // `alone`: every layer has it, so it is always drawn in full; next to experts it opens on click.
  const dense = (alone) => sublayer({
    pre: at.preMlp, post: at.postMlp, what: 'MLP', where: ['before the MLP', 'after the MLP'], draw: (top) => {
      const ff = dim('ff', a.ff);
      const opt = { bias: a.mlp_bias };
      if (alone) return { x: CX, y: mlp(top, [150, 412, CX], ff, C.mlp, opt) };
      const gt = top + 14;
      const gx = 68;
      const gw = 396;
      const head = [mlpName(a), t('dense MLP')];
      wire([[CX, top], [CX, gt + 30]], { arrow: !open.has('mlp') });
      if (!open.has('mlp')) weigh(C.mlp, (a.mlp === 'gated' ? 3 : 2) * a.d * a.ff + (a.mlp_bias ? (a.mlp === 'gated' ? 2 : 1) * a.ff + a.d : 0));
      const r = open.has('mlp') ? mlp(gt + 30, [140, 420, CX], ff, C.mlp, opt)
        : summary(gx + 12, gt + 32, gw - 24, chain(ff), 'mlp', `${mlpName(a)}: ${symShape('s', d)} → ${symShape('s', ff)} → ${symShape('s', d)}`);
      group(gx, gt, gw, r + 10 - gt, ...head, { key: 'mlp', depth: 1, slot: C.mlp, repeats: false });
      if (open.has('mlp')) line(`M${CX} ${r} V${r + 10}`);
      return { x: CX, y: r + 10 };
    },
  });

  const experts = (record) => sublayer({
    pre: at.preMlp, post: at.postMlp, what: 'MoE', where: ['before the MLP', 'after the MLP'], record, draw: (top) => {
      const [SH, RX, bx, bw] = [76, 124, 220, 244];
      const EX = bx + bw / 2;
      const E = dim('E', a.E);
      const k = dim('k', a.k);
      const ffe = dim('ff_e', a.ff_e);
      const start = fan(CX, top, a.S > 0 ? [SH, RX, EX] : [RX, EX], [SH, EX]);
      let r = matrix(RX, start, 'W_router', d, E, C.moe, t('router: one score per expert'), { room: 60 });
      if (a.router_bias) weigh(C.moe, a.E);
      wire([[RX, r], [RX, r + 18]], { label: shape('s', E) });
      // Routers with a per-expert bias (DeepSeek-V3) and LFM2's score with a sigmoid, the others with a softmax.
      const sig = a.router_bias || a.L_conv > 0;
      r = pill(RX, r + 20, sig ? 'sigmoid' : 'softmax', 'o-nl', t('router scores of the E experts, for every token'));
      wire([[RX, r], [RX, r + 10]]);
      r = pill(RX, r + 12, `${a.router_bias ? '+ b, ' : ''}top-${sym ? 'k' : a.k}`, '', `${t('keeps the k = {k} best of E = {E} experts for every token; the others do not run', { k: a.k, E: a.E })}${sig ? `\n${t('a bias per expert is added to the scores only for this choice')}` : ''}${a.router_bias ? `: E = ${fmtNum(a.E)} ${t('parameters')}\n${t('some models, such as DeepSeek-V3, first narrow the choice to a few groups of experts')}` : ''}`, a.router_bias ? C.moe : undefined);
      const route = r - 10;
      const et = start + 6;
      line(`M${EX} ${start - 2} V${et}`);
      wire([[RX + (a.router_bias ? 44 : 32), route], [bx, route]], { cls: 'o-w o-dash', label: t('expert ids'), lx: bx - 4, anchor: 'end', ly: route - (a.router_bias ? 14 : 5), tip: t('which experts run for each token') });
      const times = t('in each of the E = {E} experts', { E: a.E });
      let eb;
      if (open.has('exp')) {
        const m = mlp(et + 28, [bx + 36, bx + bw - 34, EX], ffe, C.moe, { k: a.E, room: 64, times });
        line(`M${EX} ${et} V${et + 28} M${EX} ${m} V${m + 10}`);
        eb = m + 10;
      } else {
        weigh(C.moe, a.E * (a.mlp === 'gated' ? 3 : 2) * a.d * a.ff_e);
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
          wires.push(`<g class="o-click" data-toggle="exp"${tipA(`${t('{E} experts, {k} active per token (filled)', { E: a.E, k: a.k })}\n${t('each')}: ${mlpName(a)} ${symShape('s', d)} → ${symShape('s', ffe)} → ${symShape('s', d)}`)}><rect x="${bx + 12}" y="${gy - 2}" width="${bw - 24}" height="${rows * cell + 4}" fill="transparent"/>${cells}</g>`);
          gy += rows * cell;
        }
        text(bx + 16, gy + 13, `${mlpName(a)}: ${chain(ffe)}`, 'o-mono');
        eb = gy + 22;
      }
      eb = Math.max(eb, route + 16);
      group(bx, et, bw, eb - et, sym ? `k = ${a.k} / E = ${a.E}` : `${a.k} / ${a.E}`, t('experts'), { key: 'exp', depth: 1, slot: C.moe });
      const sum = eb + 34;
      wire([[EX, eb], [EX, sum - 9]], { label: `${sym ? 'k' : a.k} × ${shape('s', d)}`, ly: eb + 18, tip: t('one output from every active expert') });
      wire([[RX, r], [RX, sum], [EX - 10, sum]], { label: shape('s', k), lx: RX + 6, ly: sum - 6, tip: `${t('router weights of the active experts')}\n${t('most models first rescale them to sum to 1')}` });
      circle(EX, sum, 'Σ', `${t('sum of the active experts, weighted by the router')}: ${both('s', d)}`);
      let end = sum + 9;
      if (a.S > 0) {
        const ffs = dim('ff_s', a.ff_s);
        weigh(C.moe, a.S * (a.mlp === 'gated' ? 3 : 2) * a.d * a.ff_s);
        const st = sum + 18;
        wire([[SH, start - 2], [SH, st]], { arrow: false });
        const sb = st + 30;
        wires.push(`<g${tipA(`${t('shared experts, active for every token: {S}', a)}\n${t('each')}: ${mlpName(a)} ${symShape('s', d)} → ${symShape('s', ffs)} → ${symShape('s', d)}`)}><rect x="68" y="${st + 24}" width="196" height="20" fill="transparent"/><text x="80" y="${sb + 8}" class="o-mono">${rich(`${mlpName(a)}: ${chain(ffs)}`)}</text></g>`);
        group(66, st, 206, 48, count('S', a.S), t('shared experts'), { depth: 1, slot: C.moe, repeats: a.S > 1 });
        const j = st + 24;
        wire([[272, j], [EX - 10, j]]);
        wire([[EX, end], [EX, j - 9]], { label: shape('s', d) });
        circle(EX, j, '+', `${t('element-wise sum')}: ${both('s', d)}`);
        end = Math.max(j + 9, st + 48 + (a.S > 1 ? 6 : 0));
        if (end > j + 9) line(`M${EX} ${j + 9} V${end}`);
      }
      return { x: EX, y: end };
    },
  });

  // ---------- the block ----------

  if (a.L_conv > 0 && L_att > 0) {
    kind('L_conv', a.L_conv, t('short conv'), conv);
    orLine();
    kind('L_att', L_att, t('attention'), () => attention(false));
  } else if (a.L_conv > 0) conv();
  else attention(true);

  if (a.L_moe > 0 && a.L_moe < a.L) {
    y += a.L_conv > 0 && L_att > 0 ? 6 : 0;
    kind('L_dense', a.L - a.L_moe, t('dense MLP'), () => dense(false));
    orLine();
    kind('L_moe', a.L_moe, 'MoE', () => experts(false));
  } else if (a.L_moe > 0) experts(true);
  else dense(true);

  group(12, blockTop, W - 12 - 10, y - blockTop, count('L', a.L), t('transformer blocks'), { depth: 0, x0: 42 });
  back.push([0.5, `<path d="M${SX} ${blockTop + 30} V${y}" class="o-stream"/>`]);

  // ---------- head ----------

  wire([[SX, y], [SX, y + 14], [CX, y + 14], [CX, y + 28]], { cls: 'o-stream', arrow: false, tip: `x ${both('s', d)}` });
  y = norm(CX, y + 28, t('Final {norm}', { norm: normName }), t('after the last block'), d, { scope: 'model' });
  wire([[CX, y], [CX, y + 18]], { label: shape('s', d) });
  y = matrix(CX, y + 20, a.tie ? 'W_embᵀ' : 'W_head', d, V, a.tie ? C.emb : C.head,
    a.tie ? t('LM head (tied to the embedding)') : 'LM head', { dashed: a.tie, record: !a.tie, scope: 'model' });
  wire([[CX, y], [CX, y + 18]], { label: shape('s', V), tip: `logits ${both('s', V)}` });
  if (a.scaling === 'caps') {
    y = pill(CX, y + 20, 'soft cap', '', `${t('soft cap: keeps the scores between −{c} and {c}', { c: CAP.logits })}: ${CAP.logits} · tanh(x / ${CAP.logits})`);
    wire([[CX, y], [CX, y + 18]]);
  }
  y = pill(CX, y + 20, 'softmax', 'o-nl', t('probability of every token in the vocabulary; when generating, only the last position is used'));
  wire([[CX, y], [CX, y + 14]]);
  text(CX, y + 27, t('next token'), 'o-strong', 'middle');
  y += 38;

  // ---------- multi-token prediction ----------

  if (a.n_mtp > 0) {
    const gx = 68;
    const gw = 396;
    const top = y + 4;
    const d2 = dim('2·d', 2 * a.d);
    const tip = t('predicts a token further ahead; training and speculative decoding only');
    if (!open.has('mtp')) {
      y = summary(gx + 12, top + 32, gw - 24, t('one more block each, fed x and the next token'), 'mtp', tip) + 10;
    } else {
      const [LX, RX] = [160, 380];
      const o = { slot: C.mtp, scope: 'mtp' };
      const opt = { scope: 'mtp', room: 130 };
      text(LX, top + 42, `x ${shape('s', d)}`, 'o-mono', 'middle');
      text(RX, top + 42, `${t('next token ids')} [s]`, 'o-mono', 'middle');
      wire([[RX, top + 47], [RX, top + 60]]);
      const eb = matrix(RX, top + 62, 'W_emb', V, d, C.mtp, t('its own copy of the token embedding'), { ...opt, op: gather, room: 60 });
      wire([[RX, eb], [RX, eb + 18]], { label: shape('s', d) });
      wire([[LX, top + 47], [LX, eb + 18]]);
      norm(LX, eb + 20, normName, 'MTP', d, o);
      let r = norm(RX, eb + 20, normName, 'MTP', d, o);
      const j = r + 18;
      wire([[LX, r], [LX, j], [CX - 11, j]]);
      wire([[RX, r], [RX, j], [CX + 11, j]]);
      circle(CX, j, '‖', `${t('concat')}: ${both('s', d2)}`);
      wire([[CX, j + 9], [CX, j + 27]], { label: shape('s', d2) });
      r = matrix(CX, j + 29, 'W_mtp', d2, d, C.mtp, t('projection back to the hidden size'), opt);
      wire([[CX, r], [CX, r + 18]], { label: shape('s', d) });
      r = pill(CX, r + 20, t('one transformer block, as above'), '', t('its attention, MLP or MoE, and norms count as MTP parameters'));
      wire([[CX, r], [CX, r + 10]]);
      r = norm(CX, r + 12, normName, 'MTP', d, o);
      wire([[CX, r], [CX, r + 10]]);
      y = matrix(CX, r + 12, 'W_head', d, V, C.mtp, t('its own copy of the LM head'), opt) + 12;
    }
    group(gx, top, gw, y - top, count('n_mtp', a.n_mtp), t('multi-token prediction (MTP)'), { key: 'mtp', depth: 1, slot: C.mtp });
    y += 10;
  }

  const body = [...back.sort((p, q) => p[0] - q[0]).map((b) => b[1]), ...wires, ...over].join('');
  return {
    svg: `<svg class="ops" viewBox="0 0 ${W} ${y}" width="${W}" height="${y}" role="group" aria-label="${esc(t('Operation graph of {name}', { name: a.name }))}">${body}</svg>`,
    weights,
  };
}

// Groups this architecture has, so "Open all" knows when everything is open.
export const groupsOf = (a) => GROUPS.filter((g) => ({
  conv: a.L_conv > 0, core: a.L_conv < a.L, mlp: a.L_moe > 0 && a.L_moe < a.L, exp: a.L_moe > 0, mtp: a.n_mtp > 0,
}[g]));
