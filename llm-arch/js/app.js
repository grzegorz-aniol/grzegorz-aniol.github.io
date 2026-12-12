import { FIELDS, DEFAULT_ARCH, normalizeArch, effectiveArch, fromHFConfig, explainHFCount } from './model.js';
import { exportSpec, readPasted, REPO } from './spec.js';
import { compute, archTags, DEFAULT_SCENARIO, PRECISIONS, OPTIMIZERS, METHODS } from './engine.js';
import { fmtNum } from './expr.js';
import { archDiagram, stackedBars, PARAM_SLOTS } from './viz.js';
import { opGraph, groupsOf } from './opgraph.js';
import { OWNERS, fetchOwnerModels, selectModels, naturalCompare } from './hub.js';
import { fetchGGUFModel, archFromGGUF, pickGGUF } from './gguf.js';
import { t, msg, errText, setLang, getLang, LANGS, LocError, missing } from './i18n.js';

const $ = (sel, root = document) => root.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ---------- formatting ----------

function human(v, unit) {
  if (unit === 'params' || unit === 'count') {
    if (unit === 'count' || Math.abs(v) < 1e3) return fmtNum(Math.round(v * 1000) / 1000);
    const [div, suf] = Math.abs(v) >= 1e12 ? [1e12, 'T'] : Math.abs(v) >= 1e9 ? [1e9, 'B'] : Math.abs(v) >= 1e6 ? [1e6, 'M'] : [1e3, 'K'];
    return `${(v / div).toFixed(2)} ${suf}`;
  }
  if (unit === 'bytes') {
    const a = Math.abs(v);
    if (a >= 2 ** 30) return `${(v / 2 ** 30).toFixed(2)} GiB`;
    if (a >= 2 ** 20) return `${(v / 2 ** 20).toFixed(1)} MiB`;
    if (a >= 2 ** 10) return `${(v / 2 ** 10).toFixed(1)} KiB`;
    return `${fmtNum(v)} B`;
  }
  if (unit === 'percent') return `${v.toFixed(2)} %`;
  if (unit === 'ratio') return Number.isInteger(v) ? String(v) : v.toFixed(3);
  return String(v);
}
const exact = (v, unit) => (unit === 'bytes' ? `${fmtNum(Math.round(v))} B` : unit === 'percent' ? `${fmtNum(v)} %` : fmtNum(v));

// n_kv -> n<sub>kv</sub>, and operators kept readable.
function formulaHTML(f) {
  return esc(f).replace(/\b([A-Za-z]+)_([A-Za-z0-9_]+)\b/g, (_, base, sub) => `${base}<sub>${sub.replace(/_/g, ',')}</sub>`);
}

// ---------- state ----------

let presets = [];
const state = {
  // Each card: { arch (as typed), orig (as loaded), kind, repo, hf_params, hf_note, count_src, warnings, info, owner },
  // or { empty: true, ... } after a failed load or Clear.
  models: [null, null],
  compare: true,
  sc: { ...DEFAULT_SCENARIO },
  diffOnly: false,
  hub: { top: 30 }, // model-list size, shared by both cards
  // Architecture section: view 'overview' (schematic) or 'ops' (operation graph). Labels in symbols or
  // numbers, and the open groups, are shared by both models.
  arch: { view: 'overview', sym: true, open: new Set() },
};

// A loaded model: `orig` keeps the values as loaded, so edits can be shown and undone.
function makeModel(arch, kind, extra = {}) {
  return { arch, orig: { ...arch }, kind, repo: null, hf_params: null, hf_note: null, count_src: null, warnings: [], ...extra };
}

function fromPreset(p) {
  const arch = normalizeArch(p.arch);
  // The note is derived again, so it follows the interface language.
  const note = p.hf_params ? explainHFCount(arch, p.hf_params, compute(arch, DEFAULT_SCENARIO).totals.params).note : null;
  return makeModel(arch, 'preset', { repo: p.repo, owner: p.repo ? ownerOf(p.repo) : null, hf_params: p.hf_params, hf_note: note ?? p.hf_note, warnings: (p.warnings ?? []).map((w) => msg(w)) });
}

// Names the page itself gives to a model are translated; real model names never are.
const OWN_NAMES = new Set(['Custom', 'Pasted config', 'Imported']);
const nameOf = (m) => (OWN_NAMES.has(m.arch.name) ? t(m.arch.name) : m.arch.name);

// Fields whose value differs from the loaded one.
const editedKeys = (m) => (m.empty ? [] : FIELDS.filter((f) => m.arch[f.key] !== m.orig[f.key]).map((f) => f.key));
const displayName = (m) => (m.empty ? t('no model loaded') : editedKeys(m).length ? t('{name} (modified)', { name: nameOf(m) }) : nameOf(m));

// The owner part of a repo id, spelled as in OWNERS when it is one of them (the Hub ignores case).
function ownerOf(repo) {
  const o = repo.split('/')[0];
  return OWNERS.find((x) => x.toLowerCase() === o.toLowerCase()) ?? o;
}

// A card whose last load failed: no architecture, empty fields, no results.
function emptyModel(owner, error, attempted) {
  return { empty: true, arch: null, repo: null, owner: owner ?? null, error, attempted, warnings: [] };
}

// ---------- model cards ----------

function renderCard(i) {
  const root = $(`#card-${i}`);
  const m = state.models[i];
  const tag = i === 0 ? 'A' : 'B';
  if (i === 1 && !state.compare) {
    root.innerHTML = `<h2><span class="tag tag-1">B</span> ${esc(t('Second model'))}</h2><p class="muted">${esc(t('Turn on “Compare two models” to add one.'))}</p>`;
    return;
  }
  const groups = [...new Set(FIELDS.map((f) => f.group))];
  // A field: label row (label, diff chip, restore button), then the input. The restore button sits
  // outside the <label>, so clicking the label text never presses it.
  const field = (f) => {
    const v = m.empty ? '' : m.arch[f.key];
    const id = `f${i}-${f.key}`;
    const sym = f.sym ? ` <code>${formulaHTML(f.sym)}</code>` : '';
    const lab = `<span class="lab"><label for="${id}">${esc(t(f.label))}${sym}</label><em class="cmp"></em><button type="button" class="reset" data-reset="${f.key}" hidden>↺</button></span>`;
    let input;
    if (f.type === 'bool') input = `<input type="checkbox" id="${id}" data-k="${f.key}" ${v ? 'checked' : ''}>`;
    else if (f.type === 'select') input = `<select id="${id}" data-k="${f.key}">${m.empty ? '<option value="" selected>—</option>' : ''}${f.options.map(([val, lbl]) => `<option value="${val}" ${val === v ? 'selected' : ''}>${esc(t(lbl))}</option>`).join('')}</select>`;
    else input = `<input type="number" id="${id}" min="${f.min ?? 0}" step="1" data-k="${f.key}" value="${esc(v)}">`;
    return `<div class="fld${f.type === 'bool' ? ' chk' : ''}" data-f="${f.key}" title="${esc(f.help ? t(f.help) : '')}">${f.type === 'bool' ? input + lab : lab + input}</div>`;
  };
  const isPreset = (p) => !m.empty && m.kind === 'preset' && p.name === m.orig.name;
  // Listed as "owner / name size", so the list groups by owner and shows which repo a preset reads.
  const presetLabel = (p) => (p.repo ? `${ownerOf(p.repo)} / ${p.name}` : p.name);
  const presetOpts = presets.map((p, j) => [p, j]).sort(([a], [b]) => naturalCompare(presetLabel(a), presetLabel(b)))
    .map(([p, j]) => `<option value="${j}" ${isPreset(p) ? 'selected' : ''}>${esc(presetLabel(p))}</option>`).join('');
  const custom = !m.empty && m.kind === 'custom';
  // The placeholder is not selectable, so picking "Custom" or any preset always fires a change.
  const presetHead = `<option value="" disabled hidden ${!custom && !presets.some(isPreset) ? 'selected' : ''}>${esc(t('choose a preset…'))}</option><option value="custom" ${custom ? 'selected' : ''}>${esc(t('Custom (default values)'))}</option>`;
  root.innerHTML = `
    <div class="head"></div>
    <div class="load">
      <label><span>${esc(t('Preset'))}</span><select data-act="preset">${presetHead}${presetOpts}</select></label>
      <div class="row2">
        <div class="lbl"><label for="own-${i}">${esc(t('Hugging Face owner'))}</label><select id="own-${i}" data-act="owner-sel"></select>
          <span class="row" data-act="owner-edit" hidden><input type="text" data-act="owner" aria-label="${esc(t('Owner name on Hugging Face'))}" placeholder="${esc(t('e.g. meta-llama'))}" autocomplete="off" spellcheck="false"><button data-act="owner-go">${esc(t('List models'))}</button></span></div>
        <label><span>${esc(t('Model'))}</span><select data-act="model-sel" disabled><option value="">${esc(t('choose an owner first'))}</option></select></label>
      </div>
      <div class="hubopts">
        <label class="inline"><span>${esc(t('Show'))}</span><select data-act="top">${[[10, t('top {n}', { n: 10 })], [30, t('top {n}', { n: 30 })], [100, t('top {n}', { n: 100 })], [0, t('all')]].map(([v, l]) => `<option value="${v}" ${v === state.hub.top ? 'selected' : ''}>${esc(l)}</option>`).join('')}</select><span>${esc(t('by downloads (30 days)'))}</span></label>
      </div>
      <label><span>${esc(t('Or any repo'))}</span><span class="row"><input type="text" data-act="repo" placeholder="${esc(t('org/model or a huggingface.co URL'))}"><button data-act="load">${esc(t('Load'))}</button></span></label>
      <label><span>${esc(t('Paste'))}</span><input type="text" data-act="paste" autocomplete="off" spellcheck="false" placeholder="${esc(t('Ctrl+V: an llm-arch model spec or a config.json'))}"></label>
      <div class="status" data-act="status">${m.error ? `<div class="err">${esc(m.error)}</div>` : ''}${(m.info ?? []).map((w) => `<div class="muted">${esc(w)}</div>`).join('')}${m.warnings.map((w) => `<div class="warn">${esc(w)}</div>`).join('')}</div>
      <div class="status" data-act="adjust"></div>
    </div>
    ${groups.map((g) => `<fieldset class="g-${g.replace(/\W+/g, '').toLowerCase()}" data-g="${esc(g)}" ${m.empty ? 'disabled' : ''}><legend>${esc(t(g))}<span class="tags"></span><span class="gmod"></span></legend><div class="grid">${FIELDS.filter((f) => f.group === g).map(field).join('')}</div>${g === 'MLP / MoE' ? `<p class="hint muted">${t('Expert fields (k, ff<sub>e</sub>, S, ff<sub>s</sub>, L<sub>moe</sub>) appear when E &gt; 0.')}</p>` : ''}</fieldset>`).join('')}`;

  renderCardHead(i);
  // Edits update the state and the results only: the inputs are never re-rendered,
  // so focus and typing are not interrupted.
  root.querySelectorAll('[data-k]').forEach((el) => {
    const f = FIELDS.find((x) => x.key === el.dataset.k);
    el.addEventListener(f.type === 'int' ? 'input' : 'change', () => {
      // A field being retyped keeps the last value for the results, but is not compared.
      if (f.type === 'int' && el.value === '') { markDiffs(); return; }
      const val = f.type === 'bool' ? el.checked : f.type === 'select' ? el.value : Number(el.value);
      const mm = state.models[i];
      mm.arch = normalizeArch({ ...mm.arch, [f.key]: val });
      renderCardHead(i);
      update();
    });
    // A field left blank shows the value the results use again.
    if (f.type === 'int') el.addEventListener('blur', () => { if (el.value === '') { el.value = state.models[i].arch[f.key]; markDiffs(); } });
    // Esc puts back the value as loaded.
    el.addEventListener('keydown', (e) => { if (e.key === 'Escape' && state.models[i].arch[f.key] !== state.models[i].orig?.[f.key]) { e.preventDefault(); restoreFields(i, [f.key]); } });
  });
  root.querySelectorAll('[data-reset]').forEach((b) => b.addEventListener('click', () => restoreFields(i, [b.dataset.reset])));
  const owner0 = m.owner; // "Custom" keeps the chosen owner list; a preset shows its own repo
  $('[data-act=preset]', root).addEventListener('change', (e) => {
    newLoad(i);
    if (e.target.value === 'custom') state.models[i] = { ...makeModel(normalizeArch({ ...DEFAULT_ARCH }), 'custom'), owner: owner0 };
    else state.models[i] = fromPreset(presets[Number(e.target.value)]);
    renderCard(i);
    update();
  });
  $('[data-act=load]', root).addEventListener('click', () => loadRepo(i, $('[data-act=repo]', root).value));
  $('[data-act=repo]', root).addEventListener('keydown', (e) => { if (e.key === 'Enter') loadRepo(i, e.target.value); });
  const ownerSel = $('[data-act=owner-sel]', root);
  const ownerEl = $('[data-act=owner]', root);
  const goBtn = $('[data-act=owner-go]', root);
  fillOwners(i);
  refreshOtherOwners(i);
  // "other owner…" turns the field into a text input in place; Enter or the button lists that owner,
  // Esc (or leaving it empty) goes back to the list.
  ownerSel.addEventListener('change', () => {
    if (ownerSel.value !== '__other') { listOwner(i, ownerSel.value); return; }
    ownerSel.hidden = true;
    $('[data-act=owner-edit]', root).hidden = false;
    ownerEl.value = '';
    ownerEl.focus();
  });
  const typed = () => {
    const v = ownerEl.value.trim();
    if (!/^[A-Za-z0-9][\w.-]{0,95}$/.test(v)) { fillOwners(i); return; }
    const owner = ownerOf(`${v}/x`);
    if (!OWNERS.includes(owner)) extraOwners.add(owner);
    state.models[i].owner = owner;
    fillOwners(i);
    refreshOtherOwners(i);
    listOwner(i, owner);
  };
  goBtn.addEventListener('click', typed);
  ownerEl.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') typed();
    if (e.key === 'Escape') { e.preventDefault(); fillOwners(i); ownerSel.focus(); }
  });
  ownerEl.addEventListener('blur', (e) => { if (e.relatedTarget !== goBtn && !ownerEl.value.trim()) fillOwners(i); });
  // Picking a model from the owner's list loads it at once.
  $('[data-act=model-sel]', root).addEventListener('change', (e) => { if (e.target.value) loadRepo(i, e.target.value); });
  $('[data-act=top]', root).addEventListener('change', (e) => { state.hub.top = Number(e.target.value); relistOwners(); });
  if (m.owner) listOwner(i, m.owner, { quiet: true });
  // Ctrl+V loads at once: the text never lands in the one-line field.
  const pasteEl = $('[data-act=paste]', root);
  pasteEl.addEventListener('paste', (e) => { e.preventDefault(); applyPasted(i, e.clipboardData.getData('text')); });
  pasteEl.addEventListener('keydown', (e) => { if (e.key === 'Enter' && pasteEl.value.trim()) applyPasted(i, pasteEl.value); });
}

// Put fields back to their loaded values, in place (no re-render, so focus stays).
function restoreFields(i, keys) {
  const m = state.models[i];
  for (const key of keys) {
    m.arch[key] = m.orig[key];
    const el = $(`#card-${i} [data-k="${key}"]`);
    if (el.type === 'checkbox') el.checked = m.arch[key];
    else el.value = m.arch[key];
  }
  renderCardHead(i);
  update();
}

// Edit marks: dashed outline and ↺ on changed fields, a count with ↺ per group.
function markEdits(i) {
  const card = $(`#card-${i}`);
  const m = state.models[i];
  if (!card.querySelector('.fld')) return;
  const edited = new Set(editedKeys(m));
  for (const f of FIELDS) {
    const el = card.querySelector(`.fld[data-f="${f.key}"]`);
    const on = edited.has(f.key);
    el.classList.toggle('mod', on);
    const btn = el.querySelector('.reset');
    btn.hidden = !on;
    if (on) {
      const was = f.type === 'int' ? fmtNum(m.orig[f.key]) : f.type === 'bool' ? t(m.orig[f.key] ? 'on' : 'off') : t(f.options.find(([v]) => v === m.orig[f.key])[1]);
      btn.title = t('Changed by hand. Loaded value: {was}. Click, or press Esc in the field, to restore it.', { was });
    }
  }
  // Fields that do not apply are hidden, their values kept: expert fields when E = 0, MLA fields for
  // standard attention (and n_kv, d_h for MLA), the kernel size without short-conv layers.
  const shown = effectiveArch(m.empty ? DEFAULT_ARCH : m.arch).arch;
  for (const f of FIELDS) card.querySelector(`.fld[data-f="${f.key}"]`).classList.toggle('hid', Boolean(f.show && !f.show(shown)));
  card.querySelector('fieldset[data-g="MLP / MoE"]').classList.toggle('moe-off', !m.empty && m.arch.E === 0);
  card.querySelectorAll('fieldset[data-g]').forEach((fs) => {
    const keys = FIELDS.filter((f) => f.group === fs.dataset.g && edited.has(f.key)).map((f) => f.key);
    const span = fs.querySelector('.gmod');
    span.innerHTML = keys.length ? ` · ${esc(t('changed: {n}', { n: keys.length }))} <button type="button" class="reset" title="${esc(t('Restore this group'))}">↺</button>` : '';
    span.querySelector('button')?.addEventListener('click', () => restoreFields(i, keys));
  });
}

function applyPasted(i, text) {
  newLoad(i);
  const owner = state.models[i].owner;
  try {
    const got = readPasted(text);
    if (got.kind === 'spec') {
      // A spec with a repo shows that repo in the owner and model lists.
      state.models[i] = { ...got.model, owner: got.model.repo ? ownerOf(got.model.repo) : owner, info: [msg('Loaded from a pasted llm-arch model spec.')] };
    } else {
      const { arch, warnings } = fromHFConfig(got.config, 'Pasted config');
      state.models[i] = makeModel(arch, 'paste', { warnings, owner, info: [msg('Loaded from a pasted config.json.')] });
    }
  } catch (err) {
    // A failed load never leaves the previous model's fields on screen.
    state.models[i] = emptyModel(owner, msg('Pasted text: {reason}.', { reason: errText(err) }));
  }
  renderCard(i);
  update();
}

// Copy to the clipboard; the textarea fallback covers browsers that refuse the API on file://.
async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.cssText = 'position:fixed;opacity:0';
    document.body.append(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    return ok;
  }
}

function renderCardHead(i) {
  const m = state.models[i];
  const head = $(`#card-${i} .head`);
  const tag = `<span class="tag tag-${i}">${i === 0 ? 'A' : 'B'}</span>`;
  if (m.empty) {
    head.innerHTML = `
      <h2>${tag} ${esc(t('No model loaded'))}</h2>
      <p class="muted small">${m.attempted ? `${esc(t('Loading {repo} failed.', { repo: m.attempted }))} ` : ''}${esc(t('Choose a preset, or a model from the lists below.'))}</p>`;
    return;
  }
  const n = editedKeys(m).length;
  const hf = m.hf_params ? t(m.count_src === 'gguf' ? 'GGUF tensor count: {n}' : 'Hugging Face count: {n}', { n: human(m.hf_params, 'params') }) : t('no reference count');
  head.innerHTML = `
    <div class="head-row">
      <h2>${tag} ${esc(nameOf(m))}${n ? ` <span class="modified">${esc(t('modified ({n})', { n }))}</span>` : ''}</h2>
      <span class="acts">
        ${n ? `<button class="plain" data-act="restore-all" title="${esc(t('Put every field back to its loaded value'))}">${esc(t('Restore all'))}</button>` : ''}
        <button class="plain" data-act="copy" title="${esc(t('Copy this model as JSON, to paste into a card here or elsewhere'))}">${esc(t('Copy spec'))}</button>
        <button class="plain" data-act="clear" title="${esc(t('Empty this card'))}">${esc(t('Clear'))}</button>
      </span>
    </div>
    <p class="archsum"></p>
    <p class="muted small">${m.repo ? `<a href="https://huggingface.co/${esc(m.repo)}" target="_blank" rel="noopener">${esc(m.repo)}</a> · ` : ''}${esc(hf)}</p>`;
  $('[data-act=copy]', head).addEventListener('click', async (e) => {
    const ok = await copyText(JSON.stringify(exportSpec(state.models[i]), null, 2));
    e.target.textContent = t(ok ? 'Copied' : 'Copy failed');
    setTimeout(() => { e.target.textContent = t('Copy spec'); }, 2000);
  });
  $('[data-act=restore-all]', head)?.addEventListener('click', () => {
    state.models[i].arch = { ...state.models[i].orig };
    renderCard(i);
    update();
  });
  $('[data-act=clear]', head).addEventListener('click', () => {
    newLoad(i);
    state.models[i] = emptyModel(state.models[i].owner);
    renderCard(i);
    update();
  });
}

// Owner -> { total, models }, fetched once per page view.
const ownerLists = new Map();

// Owners in use that are not in OWNERS (typed, or from a preset, repo or spec), offered in both cards.
const extraOwners = new Set();

// The owner <select>: listed and extra owners in natural order, the card's owner selected, then
// "other owner…". Also leaves the in-place text input.
function fillOwners(i) {
  const card = $(`#card-${i}`);
  const sel = card?.querySelector('[data-act=owner-sel]');
  if (!sel) return;
  const own = state.models[i].owner;
  if (own && !OWNERS.includes(own)) extraOwners.add(own);
  const all = [...OWNERS, ...extraOwners].sort(naturalCompare);
  sel.innerHTML = `<option value="" ${own ? '' : 'selected'}>${esc(t('choose an owner…'))}</option>`
    + all.map((o) => `<option value="${esc(o)}" ${o === own ? 'selected' : ''}>${esc(o)}</option>`).join('')
    + `<option value="__other">${esc(t('other owner…'))}</option>`;
  sel.hidden = false;
  card.querySelector('[data-act=owner-edit]').hidden = true;
}

// The other card offers the same owners; its selection stays, and an owner being typed there is not interrupted.
function refreshOtherOwners(i) {
  const other = $(`#card-${1 - i} [data-act=owner-edit]`);
  if (other && other.hidden) fillOwners(1 - i);
}

// Per card: the latest owner-list request and the latest model load. A slower, earlier request
// that finishes after a newer one is dropped, so the user's last choice always wins.
const listSeq = [0, 0];
const loadSeq = [0, 0];
const newLoad = (i) => ++loadSeq[i];

async function listOwner(i, owner, { quiet = false } = {}) {
  const my = ++listSeq[i];
  owner = owner.trim();
  state.models[i].owner = owner || null;
  const status = $(`#card-${i} [data-act=status]`);
  const list = $(`#card-${i} [data-act=model-sel]`);
  list.disabled = true;
  list.innerHTML = `<option value="">${esc(t(owner ? 'loading…' : 'choose an owner first'))}</option>`;
  if (!owner) return;
  if (!quiet) status.innerHTML = `<div class="muted"><span class="spin"></span>${esc(t('Loading the model list…'))}</div>`;
  try {
    if (!ownerLists.has(owner)) {
      const fetched = await fetchOwnerModels(owner);
      ownerLists.set(owner, fetched);
      if (my !== listSeq[i]) return;
    }
    const { total, capped, models } = ownerLists.get(owner);
    state.models[i].owner = owner;
    const { matching, shown } = selectModels(models, state.hub);
    const current = state.models[i].repo;
    // The loaded model is always in its owner's list, even outside the top N or the filter.
    const extra = current && ownerOf(current).toLowerCase() === owner.toLowerCase() && !shown.some((x) => x.id.toLowerCase() === current.toLowerCase())
      ? `<option value="${esc(current)}" selected>${esc(current.split('/')[1])}</option>` : '';
    list.innerHTML = `<option value="">${esc(t('choose a model ({n})…', { n: shown.length }))}</option>${extra}` + shown.map((x) => {
      const text = [x.name, x.params ? human(x.params, 'params') : '', x.gated ? `· ${t('gated')}` : '', x.unsupported ? `· ${t('not supported')}` : ''].filter(Boolean).join(' ');
      // Unsupported architectures stay visible but cannot be picked.
      return `<option value="${esc(x.id)}" ${current && x.id.toLowerCase() === current.toLowerCase() ? 'selected' : ''} ${x.unsupported ? 'disabled' : ''}>${esc(text)}</option>`;
    }).join('');
    list.disabled = false;
    const unsupported = shown.filter((x) => x.unsupported).length;
    const line = t('{owner}: the {shown} most downloaded of {matching} full-precision text LLMs, sorted by name ({total} repos in total; quantized copies, adapters and tokenizers hidden).',
    { owner, shown: shown.length, matching, total: `${total}${capped ? '+' : ''}` });
    const uns = unsupported ? ` ${t('Not supported (hybrid or non-Transformer): {n}.', { n: unsupported })}` : '';
    if (!quiet) status.innerHTML = `<div class="muted">${esc(line + uns)} ${esc(t('Pick one in “Model”.'))}</div>`;
  } catch (err) {
    if (my !== listSeq[i]) return;
    list.innerHTML = `<option value="">${esc(t('could not load the list'))}</option>`;
    if (!quiet) status.innerHTML = `<div class="err">${esc(errText(err))}</div>`;
  }
}

// List size changed: refresh the lists of both cards and keep the size selects in step.
function relistOwners() {
  for (const i of [0, 1]) {
    const card = $(`#card-${i}`);
    if (!card.querySelector('[data-act=top]')) continue;
    card.querySelector('[data-act=top]').value = String(state.hub.top);
    if (state.models[i].owner) listOwner(i, state.models[i].owner);
  }
}

async function loadRepo(i, input) {
  const status = $(`#card-${i} [data-act=status]`);
  const repo = input.trim().replace(/^https?:\/\/huggingface\.co\//, '').split('/').slice(0, 2).join('/');
  if (!REPO.test(repo)) {
    status.innerHTML = `<div class="err">${esc(t('Give a repo as org/model.'))}</div>`;
    return;
  }
  const my = newLoad(i);
  const alive = () => my === loadSeq[i];
  status.innerHTML = `<div class="muted"><span class="spin"></span>${esc(t('Loading…'))}</div>`;
  const btn = $(`#card-${i} [data-act=load]`);
  btn.disabled = true;
  btn.textContent = t('Loading…');
  try {
    const res = await fetch(`https://huggingface.co/${repo}/resolve/main/config.json`);
    if (!alive()) return;
    // The Hub answers 401 alike for missing, private and gated repos.
    if (res.status === 401 || res.status === 403) throw new LocError('{repo}: not found, private, or gated (needs a Hugging Face login). Check the name; for a gated model paste its config.json into Paste, or load a public mirror.', { repo });
    if (res.status === 404) { await loadGGUF(i, repo, alive); return; }
    if (!res.ok) throw new LocError('config.json: HTTP {status}', { status: res.status });
    const { arch, warnings, multimodal } = fromHFConfig(await res.json(), repo.split('/')[1]);
    if (!alive()) return;
    let hf = null;
    try {
      const info = await (await fetch(`https://huggingface.co/api/models/${repo}`)).json();
      hf = info.safetensors?.total ?? null;
    } catch { /* the count is optional */ }
    if (!alive()) return;
    const ours = compute(arch, state.sc).totals.params;
    const { note, unexplained } = explainHFCount(arch, hf, ours, { multimodal });
    if (unexplained) warnings.push(msg('Our count differs from Hugging Face by {n} parameters: check the fields.', { n: fmtNum(unexplained) }));
    state.models[i] = makeModel(arch, 'hf', { repo, hf_params: hf, hf_note: note, warnings, owner: ownerOf(repo) });
    renderCard(i);
    update();
  } catch (err) {
    if (!alive()) return;
    // A failed load never leaves the previous model's fields on screen.
    state.models[i] = emptyModel(state.models[i].owner, errText(err), repo);
    renderCard(i);
    update();
  }
}

// A repo without config.json: read the architecture from the header of one of its GGUF files.
async function loadGGUF(i, repo, alive) {
  const status = $(`#card-${i} [data-act=status]`);
  const infoRes = await fetch(`https://huggingface.co/api/models/${repo}`);
  if (!alive()) return;
  if (!infoRes.ok) throw new LocError('No config.json, and the repo info failed: HTTP {status}', { status: infoRes.status });
  const info = await infoRes.json();
  const file = pickGGUF((info.siblings ?? []).map((s) => s.rfilename));
  if (!file) {
    const base = [].concat(info.cardData?.base_model ?? [])[0];
    if (base) throw new LocError('This repo has no config.json and no .gguf file. Its base model is {base}: try loading that.', { base: String(base).slice(0, 120) });
    throw new LocError('This repo has no config.json and no .gguf file.');
  }
  status.innerHTML = `<div class="muted"><span class="spin"></span>${esc(t('No config.json: reading the header of {file}…', { file }))}</div>`;
  const urlOf = (f) => `https://huggingface.co/${repo}/resolve/main/${f.split('/').map(encodeURIComponent).join('/')}`;
  const header = await fetchGGUFModel(file, urlOf);
  if (!alive()) return;
  const { arch, warnings, params, extra, extraParams } = archFromGGUF(header, repo.split('/')[1].replace(/-GGUF$/i, ''));
  const mib = (header.fetched / 2 ** 20).toFixed(0);
  const notes = [header.shards > 1
    ? msg('No config.json in this repo: the architecture was read from the headers of all {n} shards of {file} ({mib} MiB downloaded, no weights).', { n: header.shards, file, mib })
    : msg('No config.json in this repo: the architecture was read from the header of {file} ({mib} MiB downloaded, no weights).', { file, mib })];
  if (header.splitWarning) warnings.push(header.splitWarning);
  const ours = compute(arch, state.sc).totals.params;
  const note = extra.length
    ? msg('sum of all tensor sizes in the header; includes {n} values in tensors the calculator does not model: {list}', { n: fmtNum(extraParams), list: { toString: () => extra.map(String).join(', ') } })
    : msg('sum of all tensor sizes in the header');
  if (params - ours !== extraParams) warnings.push(msg('Our count differs from the GGUF tensors by {n} parameters beyond the unmodelled tensors: check the fields.', { n: fmtNum(params - ours - extraParams) }));
  state.models[i] = makeModel(arch, 'gguf', { repo, hf_params: params, hf_note: note, count_src: 'gguf', warnings, info: notes, owner: ownerOf(repo) });
  renderCard(i);
  update();
}

// ---------- scenario ----------

const SC_FIELDS = [
  { key: 'T', sym: 'T', label: 'Context tokens (prompt + output)', group: 'Inference', type: 'int' },
  { key: 'B', sym: 'B', label: 'Concurrent sequences', group: 'Inference', type: 'int' },
  { key: 'w_bits', sym: 'w_bits', label: 'Weight precision', group: 'Inference', type: 'select', num: true,
    options: [[32, 'FP32'], [16, 'BF16 / FP16'], [8, 'INT8 / FP8'], [4, '4-bit']] },
  { key: 'kv_bits', sym: 'kv_bits', label: 'KV-cache precision', group: 'Inference', type: 'select', num: true,
    options: [[32, 'FP32'], [16, 'BF16 / FP16'], [8, '8-bit'], [4, '4-bit']] },
  { key: 'method', label: 'Method', group: 'Training', type: 'select', options: Object.entries(METHODS) },
  { key: 'prec', label: 'Precision (full training)', group: 'Training', type: 'select',
    options: Object.entries(PRECISIONS).map(([k, v]) => [k, v.label]), only: (sc) => sc.method === 'full' },
  { key: 'opt', label: 'Optimizer', group: 'Training', type: 'select', options: Object.entries(OPTIMIZERS).map(([k, v]) => [k, v.label]) },
  { key: 'b', sym: 'b', label: 'Micro-batch size', group: 'Training', type: 'int' },
  { key: 's', sym: 's', label: 'Sequence length', group: 'Training', type: 'int' },
  { key: 'ckpt', label: 'Gradient checkpointing', group: 'Training', type: 'bool' },
  { key: 'attn', label: 'Attention kernel', group: 'Training', type: 'select',
    options: [['flash', 'FlashAttention / memory-efficient SDPA'], ['eager', 'eager (materializes s × s)']] },
  { key: 'loss', label: 'Cross-entropy', group: 'Training', type: 'select',
    options: [['standard', 'standard (full logits)'], ['fused', 'fused / chunked (e.g. Liger)']] },
  { key: 'ovh', sym: 'ovh', label: 'Framework overhead, %', group: 'Training', type: 'int' },
  { key: 'r', sym: 'r', label: 'LoRA rank', group: 'LoRA / QLoRA', type: 'int', only: (sc) => sc.method !== 'full' },
  { key: 'lora_attn', label: 'Adapt attention (Q, K, V, O)', group: 'LoRA / QLoRA', type: 'bool', only: (sc) => sc.method !== 'full' },
  { key: 'lora_mlp', label: 'Adapt MLP / experts', group: 'LoRA / QLoRA', type: 'bool', only: (sc) => sc.method !== 'full' },
  { key: 'dq', label: 'Double quantization', group: 'LoRA / QLoRA', type: 'bool', only: (sc) => sc.method === 'qlora' },
];

function renderScenario() {
  const root = $('#scenario');
  const groups = [...new Set(SC_FIELDS.map((f) => f.group))];
  const field = (f) => {
    const v = state.sc[f.key];
    const id = `s-${f.key}`;
    const dis = f.only && !f.only(state.sc) ? 'disabled' : '';
    const sym = f.sym ? ` <code>${formulaHTML(f.sym)}</code>` : '';
    const lab = `<span class="lab"><label for="${id}">${esc(t(f.label))}${sym}</label><button type="button" class="reset" data-sreset="${f.key}" hidden>↺</button></span>`;
    let input;
    if (f.type === 'bool') input = `<input type="checkbox" id="${id}" data-s="${f.key}" ${v ? 'checked' : ''} ${dis}>`;
    else if (f.type === 'select') input = `<select id="${id}" data-s="${f.key}" ${dis}>${f.options.map(([val, lbl]) => `<option value="${esc(val)}" ${String(val) === String(v) ? 'selected' : ''}>${esc(t(lbl))}</option>`).join('')}</select>`;
    else input = `<input type="number" id="${id}" min="0" step="1" data-s="${f.key}" value="${esc(v)}" ${dis}>`;
    return `<div class="fld${f.type === 'bool' ? ' chk' : ''}${dis ? ' off' : ''}" data-sf="${f.key}">${f.type === 'bool' ? input + lab : lab + input}</div>`;
  };
  root.innerHTML = groups.map((g) => `<fieldset class="g-${g.replace(/\W+/g, '').toLowerCase()}"><legend>${esc(t(g))}</legend><div class="grid">${SC_FIELDS.filter((f) => f.group === g).map(field).join('')}</div></fieldset>`).join('');
  root.querySelectorAll('[data-s]').forEach((el) => {
    const f = SC_FIELDS.find((x) => x.key === el.dataset.s);
    el.addEventListener(f.type === 'int' ? 'input' : 'change', () => {
      if (f.type === 'int' && el.value === '') return;
      state.sc[f.key] = f.type === 'bool' ? el.checked : f.type === 'int' || f.num ? Math.max(0, Math.round(Number(el.value)) || 0) : el.value;
      syncScenario();
      update();
    });
    if (f.type === 'int') el.addEventListener('blur', () => { if (el.value === '') el.value = state.sc[f.key]; });
    el.addEventListener('keydown', (e) => { if (e.key === 'Escape' && state.sc[f.key] !== DEFAULT_SCENARIO[f.key]) { e.preventDefault(); resetScenario([f.key]); } });
  });
  root.querySelectorAll('[data-sreset]').forEach((b) => b.addEventListener('click', () => resetScenario([b.dataset.sreset])));
}

function resetScenario(keys) {
  for (const key of keys) {
    state.sc[key] = DEFAULT_SCENARIO[key];
    const el = $(`#scenario [data-s="${key}"]`);
    if (el.type === 'checkbox') el.checked = state.sc[key];
    else el.value = state.sc[key];
  }
  syncScenario();
  update();
}

// Scenario fields changed from the defaults get the same dashed outline and ↺.
function markScenario() {
  let n = 0;
  for (const f of SC_FIELDS) {
    const el = $(`#scenario .fld[data-sf="${f.key}"]`);
    const on = state.sc[f.key] !== DEFAULT_SCENARIO[f.key];
    n += on;
    el.classList.toggle('mod', on);
    const btn = el.querySelector('.reset');
    btn.hidden = !on;
    if (on) {
      const d = DEFAULT_SCENARIO[f.key];
      const def = f.type === 'bool' ? t(d ? 'on' : 'off') : f.options ? t(f.options.find(([v]) => String(v) === String(d))[1]) : fmtNum(d);
      btn.title = t('Default: {d}. Click, or press Esc in the field, to restore it.', { d: def });
    }
  }
  const btn = $('#sc-reset');
  btn.hidden = n === 0;
  btn.textContent = t('Reset scenario ({n})', { n });
  btn.title = t('Put every scenario field back to its default');
}

// Enable or disable fields that only apply to some training methods.
function syncScenario() {
  for (const f of SC_FIELDS.filter((x) => x.only)) {
    const el = $(`#scenario [data-s=${f.key}]`);
    el.disabled = !f.only(state.sc);
    el.closest('.fld').classList.toggle('off', el.disabled);
  }
}

// ---------- results ----------

function cell(row) {
  if (!row) return '<td class="na">—</td>';
  if (row.unit === 'text') return `<td><div class="val txt">${esc(row.text)}</div>${row.rule ? `<div class="f">${formulaHTML(row.rule)}</div>` : ''}</td>`;
  const literal = /^[\d.]+$/.test(row.formula);
  const single = /^[A-Za-z_][A-Za-z0-9_]*$/.test(row.formula);
  return `<td>
    <div class="val">${esc(human(row.value, row.unit))}</div>
    ${literal ? '' : `<div class="f">${formulaHTML(row.formula)}</div>`}
    ${literal || single ? '' : `<div class="f sub">= ${esc(row.subst)}</div>`}
    <div class="f sub">= ${esc(exact(row.value, row.unit))}</div>
    ${row.note ? `<div class="note">${esc(row.note)}</div>` : ''}
  </td>`;
}

function ratioCell(a, b) {
  if (!a || !b) return '<td class="ratio"></td>';
  // A number on one side and a text on the other (e.g. MoE vs dense): no ratio, just "differs".
  if ((a.unit === 'text') !== (b.unit === 'text')) return `<td class="ratio">${esc(t('differs'))}</td>`;
  if (a.unit === 'text') return `<td class="ratio">${a.text === b.text ? '' : esc(t('differs'))}</td>`;
  if (a.value === b.value) return '<td class="ratio">=</td>';
  if (a.unit === 'percent' || a.unit === 'ratio') return `<td class="ratio">${(b.value - a.value >= 0 ? '+' : '') + human(b.value - a.value, a.unit)}</td>`;
  if (a.value === 0 || b.value === 0) return '<td class="ratio">≠</td>';
  const q = b.value / a.value;
  return `<td class="ratio">×${Math.abs(q - 1) < 0.005 ? q.toFixed(4) : q.toFixed(2)}</td>`;
}

const differs = (a, b) => a && b && ((a.unit === 'text') !== (b.unit === 'text')
  || (a.unit === 'text' ? a.text !== b.text : a.value !== b.value));

// results: [A, B] where a side is null when its card has no model; two: show the B column.
function section(title, key, results, two) {
  const [ra, rb] = results;
  const ids = [...new Set([...(ra?.[key] ?? []), ...(rb?.[key] ?? [])].map((x) => x.id))];
  if (!ids.length) return `<h3>${esc(title)}</h3><p class="muted small">${esc(t('No model loaded.'))}</p>`;
  const rows = ids.map((id) => {
    const a = ra?.[key].find((x) => x.id === id);
    const b = rb?.[key].find((x) => x.id === id);
    const h = a ?? b;
    // Compare only when both sides have a model: an empty side is not a difference.
    const diff = Boolean(ra && rb) && (differs(a, b) || !(a && b));
    if (state.diffOnly && ra && rb && !diff) return '';
    // Ids of numeric rows are symbols other formulas use; property rows are never referenced.
    const idLine = key === 'props' ? '' : `<div class="id">${formulaHTML(id)}</div>`;
    return `<tr class="${h.strong ? 'strong' : ''} ${diff ? 'diff' : ''}">
      <th>${esc(h.label)}${h.approx ? ` <span class="approx" title="${esc(t('approximate estimate'))}">≈</span>` : ''}${idLine}</th>
      ${cell(a)}${two ? cell(b) + ratioCell(a, b) : ''}</tr>`;
  }).join('');
  const nm = (i) => esc(displayName(state.models[i]));
  const head = two ? `<th class="col-a">A: ${nm(0)}</th><th class="col-b">B: ${nm(1)}</th><th>${esc(t('B vs A'))}</th>` : `<th class="col-a">A: ${nm(0)}</th>`;
  return `<h3>${esc(title)}</h3><table class="res ${two ? 'two' : 'one'}"><thead><tr><th>${esc(t('Quantity'))}</th>${head}</tr></thead><tbody>${rows}</tbody></table>`;
}

// Mark fields where A and B differ: a violet glow on both sides, and a chip with ▲/▼ and the
// percentage relative to the other side for numbers (arrow only against zero), ≠ otherwise.
// Architecture labels: in each group legend and, joined, under the model name. Each says what it means
// on hover; a label the other model lacks in the same group gets the comparison glow, and its hover
// names what the other model has there instead.
function markTags() {
  const tags = [0, 1].map((i) => (state.models[i].empty || (i === 1 && !state.compare) ? null : archTags(state.models[i].arch)));
  for (const i of [0, 1]) {
    const card = $(`#card-${i}`);
    if (!tags[i] || !card.querySelector('.fld')) continue;
    const other = tags[1 - i];
    const chip = (g, x) => {
      const dif = other && !other[g].some((y) => y.text === x.text);
      const tip = dif ? `${x.help}\n${t('{o} has here: {list}', { o: i === 0 ? 'B' : 'A', list: other[g].map((y) => y.text).join(', ') || t('none') })}` : x.help;
      return `<span class="tg${dif ? ' dif' : ''}" title="${esc(tip)}">${esc(x.text)}</span>`;
    };
    card.querySelectorAll('fieldset[data-g]').forEach((fs) => {
      const g = fs.dataset.g;
      fs.querySelector('.tags').innerHTML = tags[i][g].map((x) => chip(g, x)).join('');
    });
    const sum = card.querySelector('.archsum');
    if (sum) sum.innerHTML = Object.entries(tags[i]).flatMap(([g, xs]) => xs.map((x) => chip(g, x))).join('');
  }
}

function markDiffs() {
  for (const f of FIELDS) {
    const els = [0, 1].map((i) => $(`#card-${i} .fld[data-f="${f.key}"]`));
    // Numbers are read from the inputs, so a field being retyped (blank) is never compared.
    const val = (i) => {
      if (f.type !== 'int') return state.models[i].arch[f.key];
      const raw = els[i].querySelector('input').value;
      return raw === '' ? null : Number(raw);
    };
    // Compared only where the field applies to both models (a hidden MLA field is not a difference).
    const both = state.compare && els[0] && els[1] && !state.models[0].empty && !state.models[1].empty
      && !els[0].classList.contains('hid') && !els[1].classList.contains('hid');
    const vals = both ? [val(0), val(1)] : [null, null];
    els.forEach((el, i) => {
      if (!el) return;
      const em = el.querySelector('.cmp');
      const mine = vals[i];
      const other = vals[1 - i];
      const differ = both && mine !== null && other !== null && mine !== other;
      el.classList.toggle('dif', differ);
      em.textContent = '';
      em.title = '';
      if (!differ) return;
      const otherTag = i === 0 ? 'B' : 'A';
      if (f.type === 'int') {
        const up = mine > other;
        const pct = other !== 0 ? (100 * (mine - other)) / other : null;
        const p = pct === null ? '' : Math.abs(pct) >= 10 ? ` ${pct > 0 ? '+' : '−'}${Math.round(Math.abs(pct))} %` : ` ${pct > 0 ? '+' : '−'}${Math.abs(pct).toFixed(1)} %`;
        em.textContent = `${up ? '▲' : '▼'}${p}`;
        em.title = t(up ? 'Higher than {o}: {a} vs {b}' : 'Lower than {o}: {a} vs {b}', { o: otherTag, a: fmtNum(mine), b: fmtNum(other) });
      } else {
        em.textContent = '≠';
        em.title = t('Differs from {o}', { o: otherTag });
      }
    });
  }
}

// Architecture section: the operation graph or the overview schematic of each model.
let drawn = { results: [], names: [] }; // what update() computed last, so a click redraws only this section
function renderDiagrams() {
  const { view, sym, open } = state.arch;
  const { results, names } = drawn;
  const ops = view === 'ops';
  const draw = (r) => (ops ? opGraph(r.arch, { sym, open, kvTok: r.inf.find((x) => x.id === 'kv_tok')?.value }).svg : archDiagram(r.arch));
  const root = $('#diagrams');
  root.classList.toggle('ops', ops);
  root.innerHTML = results.map((r, k) => `<figure><figcaption>${esc(names[k])}</figcaption>${r ? draw(r) : `<p class="muted small">${esc(t('No model loaded.'))}</p>`}</figure>`).join('');
  document.querySelectorAll('[data-view]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.view === view)));
  document.querySelectorAll('[data-dims]').forEach((b) => b.setAttribute('aria-pressed', String((b.dataset.dims === 'sym') === sym)));
  document.querySelectorAll('[data-only]').forEach((el) => { el.hidden = el.dataset.only !== view; });
  $('.arch-bar .sw').setAttribute('aria-label', t('View'));
  $('.arch-bar .dims .sw').setAttribute('aria-label', t('Dimensions'));
  const groups = new Set(results.flatMap((r) => (r ? groupsOf(r.arch) : [])));
  $('#ops-open').disabled = [...groups].every((g) => open.has(g));
  $('#ops-close').disabled = ![...groups].some((g) => open.has(g));
  // Colors of the components these models have, with the names and colors of the parameter bars.
  const parts = new Map(results.flatMap((r) => (r ? r.bars.params.filter(([, , v]) => v > 0) : [])).map(([key, lbl]) => [key, lbl]));
  $('#ops-colors').innerHTML = Object.keys(PARAM_SLOTS).filter((k) => parts.has(k)).map((k) => `<span class="lg"><i style="background:var(--c${PARAM_SLOTS[k]})"></i>${esc(parts.get(k))}</span>`).join('');
}

function setGroups(open) {
  state.arch.open = new Set(open);
  $('#tip').hidden = true;
  renderDiagrams();
}

function archControls() {
  document.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => { state.arch.view = b.dataset.view; renderDiagrams(); }));
  document.querySelectorAll('[data-dims]').forEach((b) => b.addEventListener('click', () => { state.arch.sym = b.dataset.dims === 'sym'; renderDiagrams(); }));
  $('#ops-open').addEventListener('click', () => setGroups(drawn.results.flatMap((r) => (r ? groupsOf(r.arch) : []))));
  $('#ops-close').addEventListener('click', () => setGroups([]));
  const root = $('#diagrams');
  const flip = (el) => {
    const key = el.dataset.toggle;
    const side = [...root.children].indexOf(el.closest('figure'));
    const focused = document.activeElement === el;
    const open = new Set(state.arch.open);
    if (!open.delete(key)) open.add(key);
    setGroups(open);
    // The graph was redrawn: a keyboard user stays on the same button.
    if (focused) root.children[side]?.querySelector(`[data-toggle="${key}"][role=button]`)?.focus();
  };
  root.addEventListener('click', (e) => { const el = e.target.closest('[data-toggle]'); if (el) flip(el); });
  root.addEventListener('keydown', (e) => {
    const el = e.target.closest('[data-toggle]');
    if (el && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); flip(el); }
  });
}

function update() {
  const idx = state.compare ? [0, 1] : [0];
  const models = idx.map((i) => state.models[i]);
  const results = models.map((m) => (m.empty ? null : compute(m.arch, state.sc, { ...m, modified: editedKeys(m).length > 0 })));
  const names = models.map((m, k) => `${k === 0 ? 'A' : 'B'}: ${displayName(m)}`);

  drawn = { results, names };
  renderDiagrams();
  // Limits applied by the formulas (e.g. L_moe > L), shown live in the card.
  idx.forEach((i, k) => {
    const el = $(`#card-${i} [data-act=adjust]`);
    if (el) el.innerHTML = (results[k]?.notes ?? []).map((n) => `<div class="warn">${esc(n)}</div>`).join('');
  });

  const bars = (key, fmtUnit, slotOf) => {
    const series = results.map((r, k) => r && { name: names[k], total: r.totals[key], segments: r.bars[key] }).filter(Boolean);
    return series.length ? stackedBars(series, (v) => human(v, fmtUnit), slotOf) : `<p class="muted small">${esc(t('No model loaded.'))}</p>`;
  };
  $('#bars-params').innerHTML = bars('params', 'params', (i, k) => PARAM_SLOTS[k]);
  $('#bars-inf').innerHTML = bars('inf', 'bytes');
  $('#bars-train').innerHTML = bars('train', 'bytes');
  idx.forEach(markEdits);
  markDiffs();
  markTags();
  markScenario();
  $('#train-title').textContent = t('Training memory, one GPU: {m}', { m: t(METHODS[state.sc.method]) });

  const pair = state.compare ? results : [results[0], null];
  $('#results').innerHTML = [
    section(t('Architecture properties'), 'props', pair, state.compare),
    section(t('Parameters'), 'params', pair, state.compare),
    section(t('Inference memory'), 'inf', pair, state.compare),
    section(t('Training memory'), 'train', pair, state.compare),
  ].join('');
}

// Shared tooltip for bar segments.
function tooltip() {
  const tip = $('#tip');
  document.addEventListener('mouseover', (e) => {
    const el = e.target.closest('[data-tip]');
    if (!el) { tip.hidden = true; return; }
    tip.textContent = el.dataset.tip;
    tip.hidden = false;
  });
  // Keyboard: bar segments are focusable and show the same tip next to themselves.
  document.addEventListener('focusin', (e) => {
    const el = e.target.closest('[data-tip]');
    if (!el) return;
    tip.textContent = el.dataset.tip;
    tip.hidden = false;
    const r = el.getBoundingClientRect();
    tip.style.left = `${Math.min(r.left, window.innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${r.bottom + 6}px`;
  });
  document.addEventListener('focusout', (e) => { if (e.target.closest('[data-tip]')) tip.hidden = true; });
  document.addEventListener('mousemove', (e) => {
    if (tip.hidden) return;
    tip.style.left = `${Math.min(e.clientX + 12, window.innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${e.clientY + 14}px`;
  });
}

// ---------- language ----------

// Static texts carry data-i18n="key": their English is read from the page once, the Polish comes
// from the dictionary under the same key (prefixed "html:" when the text holds markup).
const staticEn = new Map();
function translateStatic() {
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    if (!staticEn.has(el)) staticEn.set(el, el.innerHTML);
    el.innerHTML = getLang() === 'en' ? staticEn.get(el) : t(`html:${el.dataset.i18n}`);
  });
  document.documentElement.lang = getLang();
  document.title = t('LLM architecture calculator');
  document.querySelectorAll('[data-lang]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.lang === getLang())));
}

// The language in the address (?lang=pl), so a saved or shared link opens in that language.
function urlLang() {
  const l = new URLSearchParams(location.search).get('lang');
  return LANGS.includes(l) ? l : null;
}

function switchLang(l) {
  setLang(l);
  try { localStorage.setItem('llm-arch:lang', getLang()); } catch { /* storage may be off on file:// */ }
  // replaceState: no reload and no extra history entry per click.
  try {
    const url = new URL(location.href);
    url.searchParams.set('lang', getLang());
    history.replaceState(history.state, '', url);
  } catch { /* some embeddings forbid it; the switch still works */ }
  translateStatic();
  renderCard(0);
  renderCard(1);
  renderScenario();
  update();
}

async function main() {
  window.__llmArchStarted = true;
  window.__llmArchMissingPL = () => [...missing]; // checked by the browser tests
  let saved = null;
  try { saved = localStorage.getItem('llm-arch:lang'); } catch { /* storage may be off */ }
  // A language in the link wins over the one remembered in this browser.
  setLang(urlLang() ?? saved ?? 'en');
  translateStatic();
  document.querySelectorAll('[data-lang]').forEach((b) => b.addEventListener('click', () => switchLang(b.dataset.lang)));
  // The bundle embeds the presets, so the page also works when opened as a file.
  presets = window.__LLM_ARCH_PRESETS ?? await (await fetch('data/presets.json')).json();
  state.models = [fromPreset(presets.find((p) => p.name === 'Qwen3 8B')), fromPreset(presets.find((p) => p.name === 'Llama 3.1 8B'))];
  $('#compare').checked = state.compare;
  $('#compare').addEventListener('change', (e) => {
    state.compare = e.target.checked;
    document.body.classList.toggle('single', !state.compare);
    renderCard(1);
    update();
  });
  $('#diffonly').addEventListener('change', (e) => { state.diffOnly = e.target.checked; update(); });
  $('#sc-reset').addEventListener('click', () => resetScenario(SC_FIELDS.map((f) => f.key)));
  document.body.classList.toggle('single', !state.compare);
  renderCard(0);
  renderCard(1);
  renderScenario();
  tooltip();
  archControls();
  update();
}

main().catch((err) => {
  document.body.insertAdjacentHTML('afterbegin', `<div class="err">${esc(t('Failed to start: {m}', { m: err.message }))}</div>`);
});
