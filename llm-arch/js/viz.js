// Visuals: an architecture schematic (SVG) and stacked bars on a shared scale.
// Every fact drawn here is also listed as a number in the results table.

import { t } from './i18n.js';
import { mlpName as glu, normSlots, normName as normOf } from './engine.js';

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const n = (v) => String(v).replace(/\B(?=(\d{3})+(?!\d))/g, ' ');

// Component colors, shared by the schematic and the parameter bars.
// MTP shares the colour of learned positions: no supported model has both.
export const PARAM_SLOTS = { emb: 1, pos: 2, attn: 3, mlp: 4, moe: 5, norm: 6, head: 7, conv: 8, mtp: 2 };

export function archDiagram(a) {
  // Layout constants: one place to tune spacing.
  const W = 440;
  const pad = 16;
  const inner = W - 2 * pad - 24; // boxes inside the block frame
  const LINE = 16; // text line height inside a box
  const GAP = 12; // between boxes inside the block
  const ARROW = 22; // vertical room of an arrow between top-level boxes
  const parts = [];
  let y = 6;

  const label = (x, yy, text, cls = 'd-t') => parts.push(`<text x="${x}" y="${yy}" class="${cls}">${esc(text)}</text>`);
  const center = (yy, text) => parts.push(`<text x="${W / 2}" y="${yy}" text-anchor="middle" class="d-t d-muted">${esc(text)}</text>`);
  const arrow = () => {
    parts.push(`<path d="M${W / 2} ${y + 4} v${ARROW - 8}" class="d-arrow"/><path d="M${W / 2 - 4} ${y + ARROW - 9} l4 5 l4 -5" class="d-arrow d-head"/>`);
    y += ARROW;
  };
  const boxH = (nLines, extra = 0) => 30 + nLines * LINE + extra;
  const box = (x, w, h, slot, title, lines = [], dashed = false) => {
    parts.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="7" class="d-box${dashed ? ' d-dashed' : ''}" style="stroke:var(--c${slot})"/>`);
    parts.push(`<rect x="${x}" y="${y}" width="5" height="${h}" rx="2" style="fill:var(--c${slot})"/>`);
    label(x + 15, y + 20, title, 'd-t d-strong');
    lines.forEach((l, i) => label(x + 15, y + 38 + i * LINE, l, 'd-t d-muted'));
    const top = y;
    y += h;
    return top;
  };
  const normBox = (x, w, text) => box(x, w, 30, PARAM_SLOTS.norm, text);
  const normName = normOf(a);

  center(y + 12, t('token ids'));
  y += 16;
  arrow();
  box(pad, W - 2 * pad, boxH(1), PARAM_SLOTS.emb, t('Token embedding'), [`V × d = ${n(a.V)} × ${n(a.d)}`]);
  if (a.pos === 'learned') {
    arrow();
    box(pad, W - 2 * pad, boxH(1), PARAM_SLOTS.pos, t('Position embedding (learned)'), [`P × d = ${n(a.P)} × ${n(a.d)}`]);
  }
  arrow();

  // Transformer block, repeated L times.
  const blockTop = y;
  y += 34;
  const bx = pad + 12;
  const at = normSlots(a);
  if (at.preAttn) { normBox(bx, inner, t(a.parallel && !at.preMlp ? '{norm} (shared by attention and MLP)' : a.L_conv > 0 ? '{norm} (before attention or conv)' : '{norm} (pre-attention)', { norm: normName })); y += GAP; }

  // Token mixing: short convolutions in L_conv layers, attention in the rest (LFM2 hybrids).
  const L_att = a.L - a.L_conv;
  if (a.L_conv > 0) {
    box(bx, inner, boxH(2), PARAM_SLOTS.conv, t('Short conv (k = {k}), in {n} of {L} layers', { k: a.k_conv, n: a.L_conv, L: a.L }),
      [`d → 3d → ${t('conv')} → d = ${n(a.d)} → ${n(3 * a.d)} → ${n(a.d)}`, t('gated by the input; keeps the last {k} inputs, no KV cache', { k: a.k_conv })]);
    if (L_att > 0) { center(y + 14, t('or')); y += 20; }
  }
  const inLayers = a.L_conv > 0 ? ` ${t('in {n} of {L} layers', { n: L_att, L: a.L })}` : '';
  if (L_att > 0 && a.attn === 'mla') {
    const lines = [
      a.q_lora ? `Q: d → q_lora → ${t('heads')} = ${n(a.d)} → ${n(a.q_lora)} → ${a.n_q} × ${a.d_nope + a.d_rope}` : `Q: d → ${t('heads')} = ${n(a.d)} → ${a.n_q} × ${a.d_nope + a.d_rope}`,
      `KV: d → kv_lora → ${t('heads')} = ${n(a.d)} → ${n(a.kv_lora)} → ${a.n_q} × (${a.d_nope} + ${a.d_v})`,
      t('KV cache: kv_lora + d_rope = {w} values per token', { w: n(a.kv_lora + a.d_rope) }),
    ];
    box(bx, inner, boxH(lines.length), PARAM_SLOTS.attn, t('Multi-head latent attention (MLA)') + inLayers, lines);
  } else if (L_att > 0) {
    const type = t(a.n_kv === a.n_q ? 'Multi-head attention' : a.n_kv === 1 ? 'Multi-query attention' : 'Grouped-query attention') + inLayers;
    const qpg = Math.max(1, Math.round(a.n_q / a.n_kv));
    const extras = [];
    if (a.qk_norm !== 'none') extras.push('QK-norm');
    if (a.L_swa) extras.push(t('window {W} in {L_swa}/{L} layers', { W: n(a.W), L_swa: a.L_swa, L: a.L }));
    if (a.qkv_bias || a.o_bias) extras.push(t('biases'));
    const lines = [`n_q = ${a.n_q}, n_kv = ${a.n_kv}, d_h = ${a.d_h}`, t('query heads per KV head: {q}', { q: qpg })];
    if (extras.length) lines.push(extras.join(' · '));
    // Head glyphs: circles are query heads, the bar under each group is its shared KV head.
    const drawHeads = a.n_q <= 64 && a.n_kv <= a.n_q;
    const groupW = qpg * 9 + 10;
    const perRow = Math.max(1, Math.floor((inner - 30) / groupW));
    const headRows = drawHeads ? Math.ceil(a.n_kv / perRow) : 0;
    const attnTop = box(bx, inner, boxH(lines.length, headRows ? headRows * 26 + 6 : 0), PARAM_SLOTS.attn, type, lines);
    if (drawHeads) {
      const gy0 = attnTop + 30 + lines.length * LINE + 4;
      for (let g = 0; g < a.n_kv; g++) {
        const gx = bx + 15 + (g % perRow) * groupW;
        const gy = gy0 + Math.floor(g / perRow) * 26;
        for (let h = 0; h < qpg; h++) parts.push(`<circle cx="${gx + 4 + h * 9}" cy="${gy + 4}" r="3.3" style="fill:var(--c${PARAM_SLOTS.attn})"/>`);
        parts.push(`<rect x="${gx}" y="${gy + 12}" width="${Math.max(7, qpg * 9 - 1)}" height="6" rx="2" class="d-kv"/>`);
      }
    }
  }
  y += GAP;
  if (at.postAttn) { normBox(bx, inner, t('{norm} (post-attention)', { norm: normName })); y += GAP; }
  if (a.parallel) { center(y + 4, t('in parallel, on the same input')); y += 16; }
  if (at.preMlp) { normBox(bx, inner, t('{norm} (pre-MLP)', { norm: normName })); y += GAP; }

  const mlpName = a.mlp === 'gated' ? t('Gated MLP ({name})', { name: glu(a) }) : `MLP (${glu(a)})`;
  // Experts only matter in MoE layers: E > 0 with L_moe = 0 is a dense model.
  if (a.E > 0 && a.L_moe > 0) {
    const mLines = [t('E = {E} experts, k = {k} active per token', a), t('each expert: d → ff_e → d = {d} → {ff_e} → {d}', { d: n(a.d), ff_e: n(a.ff_e) })];
    if (a.S) mLines.push(t('+ shared experts: {S} (ff_s = {ff_s})', { S: a.S, ff_s: n(a.ff_s) }));
    if (a.L_moe < a.L) mLines.push(t('MoE in {L_moe} of {L} layers, dense MLP in the rest', a));
    const grid = a.E <= 256;
    const cols = Math.floor((inner - 30) / 11);
    const gRows = grid ? Math.ceil(a.E / cols) : 0;
    const top = box(bx, inner, boxH(mLines.length, gRows ? gRows * 11 + 6 : 0), PARAM_SLOTS.moe, t(a.mlp === 'gated' ? 'Mixture of experts (gated MLP)' : 'Mixture of experts (MLP)'), mLines);
    const gy0 = top + 30 + mLines.length * LINE + 2;
    for (let e = 0; e < (grid ? a.E : 0); e++) {
      const x = bx + 15 + (e % cols) * 11;
      const yy = gy0 + Math.floor(e / cols) * 11;
      parts.push(`<rect x="${x}" y="${yy}" width="8" height="8" rx="1.5" class="${e < a.k ? '' : 'd-off'}" style="${e < a.k ? `fill:var(--c${PARAM_SLOTS.moe})` : `stroke:var(--c${PARAM_SLOTS.moe})`}"/>`);
    }
  } else {
    box(bx, inner, boxH(2), PARAM_SLOTS.mlp, mlpName, [`d → ff → d = ${n(a.d)} → ${n(a.ff)} → ${n(a.d)}`, t(a.mlp_bias ? '{n} matrices with biases' : '{n} matrices', { n: a.mlp === 'gated' ? 3 : 2 })]);
  }
  if (at.postMlp) { y += GAP; normBox(bx, inner, t('{norm} (post-MLP)', { norm: normName })); }
  y += 14;
  parts.push(`<rect x="${pad}" y="${blockTop}" width="${W - 2 * pad}" height="${y - blockTop}" rx="9" class="d-block"/>`);
  label(pad + 12, blockTop + 22, t('Transformer block × L = {L}', a), 'd-t d-strong');
  arrow();

  normBox(pad, W - 2 * pad, t('Final {norm}', { norm: normName }));
  arrow();
  box(pad, W - 2 * pad, boxH(1), a.tie ? PARAM_SLOTS.emb : PARAM_SLOTS.head, a.tie ? t('LM head (tied to the embedding)') : 'LM head', [`d × V = ${n(a.d)} × ${n(a.V)}${a.head_bias ? `, ${t('with a bias')}` : ''}`], a.tie);
  arrow();
  center(y + 10, t('next-token logits'));
  y += 18;
  if (a.n_mtp > 0) {
    y += 10;
    box(pad, W - 2 * pad, boxH(2), PARAM_SLOTS.mtp, t('Multi-token prediction (MTP) × {n}', { n: a.n_mtp }),
      [t('one more block each, fed the final hidden state and the next token'), t('predicts a token further ahead; training and speculative decoding only')], true);
    y += 6;
  }

  // Block frame first so boxes draw on top of it.
  const frameIdx = parts.findIndex((p) => p.includes('d-block'));
  const [frame] = parts.splice(frameIdx, 1);
  return `<svg viewBox="0 0 ${W} ${y}" width="${W}" height="${y}" role="img" aria-label="${esc(t('Architecture schematic of {name}', { name: a.name }))}">${frame}${parts.join('')}</svg>`;
}

// series: [{ name, total, segments: [[key, label, value], ...] }]; segment order fixes the colors.
export function stackedBars(series, fmt, slotOf = (i) => i + 1) {
  const max = Math.max(...series.map((s) => s.total), 1);
  const keys = series[0].segments.map(([key, lbl], i) => ({ key, lbl, slot: slotOf(i, key) }));
  const present = keys.filter((k) => series.some((s) => s.segments.find(([key, , v]) => key === k.key && v > 0)));
  const legend = present.map((k) => `<span class="lg"><i style="background:var(--c${k.slot})"></i>${esc(k.lbl)}</span>`).join('');
  const rows = series.map((s) => {
    const segs = s.segments.map(([key, lbl, v], i) => ({ key, lbl, v, slot: keys[i].slot })).filter((x) => x.v > 0);
    const html = segs.map((x) => {
      const share = s.total ? (100 * x.v) / s.total : 0;
      const tip = `${s.name}: ${x.lbl} ${fmt(x.v)} (${share.toFixed(1)} %)`;
      return `<span class="seg" style="flex-basis:${(100 * x.v) / max}%;background:var(--c${x.slot})" data-tip="${esc(tip)}" tabindex="0" role="img" aria-label="${esc(tip)}"></span>`;
    }).join('');
    return `<div class="bar-row"><div class="bar-name">${esc(s.name)}</div><div class="bar-track">${html}</div><div class="bar-total">${esc(fmt(s.total))}</div></div>`;
  }).join('');
  return `<div class="legend">${legend}</div>${rows}`;
}
