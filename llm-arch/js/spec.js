// One model as portable JSON ("spec"): copy it from a card, paste it into a card.
// Everything pasted is untrusted: it is validated here field by field before it reaches the page.

import { FIELDS, SELECT_VALUES, MAX_INT, normalizeArch, cleanText } from './model.js';
import { msg, LocError } from './i18n.js';

export const SPEC_FORMAT = 'llm-arch-model';
const KINDS = ['preset', 'hf', 'gguf', 'paste', 'spec', 'custom'];
// Hub ids: org/name, each part starting with a letter or digit (no '.', '..' or '-' segments).
export const REPO = /^[A-Za-z0-9][\w.-]{0,95}\/[A-Za-z0-9][\w.-]{0,95}$/;
const MAX_PASTE = 1 << 20;

const isObj = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);
const validValue = (f, v) => (f.type === 'int' ? Number.isInteger(v) && v >= 0 && v <= MAX_INT
  : f.type === 'bool' ? typeof v === 'boolean' : SELECT_VALUES[f.key].includes(v));

// Model state -> spec. `loaded` is the full architecture as loaded, `edited` only the changed fields.
export function exportSpec(m) {
  const loaded = {};
  const edited = {};
  for (const f of FIELDS) {
    loaded[f.key] = m.orig[f.key];
    if (m.arch[f.key] !== m.orig[f.key]) edited[f.key] = m.arch[f.key];
  }
  const spec = { format: SPEC_FORMAT, version: 1, name: m.orig.name, source: { kind: m.kind ?? 'custom', ...(m.repo ? { repo: m.repo } : {}) }, loaded };
  if (Object.keys(edited).length) spec.edited = edited;
  if (m.hf_params) {
    spec.reference = { params: m.hf_params, source: m.count_src === 'gguf' ? 'gguf' : 'safetensors', ...(m.hf_note ? { note: m.hf_note.en ?? String(m.hf_note) } : {}) };
  }
  return spec;
}

// Spec -> model state. Throws with a short reason on anything malformed.
export function importSpec(o) {
  if (!isObj(o) || o.format !== SPEC_FORMAT) throw new LocError('not an llm-arch model spec');
  if (o.version !== 1) throw new LocError('spec version {v} is not supported (expected 1)', { v: cleanText(String(o.version), '?', 12) });
  const bad = [];
  let unknown = 0;
  const fields = (obj, where) => {
    const out = {};
    if (obj === undefined) return out;
    if (!isObj(obj)) { bad.push(where); return out; }
    for (const [k, v] of Object.entries(obj)) {
      const f = FIELDS.find((x) => x.key === k);
      if (!f) { unknown++; continue; }
      if (validValue(f, v)) out[k] = v;
      else bad.push(`${where}.${k}`);
    }
    return out;
  };
  if (!isObj(o.loaded)) throw new LocError('the spec has no "loaded" architecture');
  const loaded = fields(o.loaded, 'loaded');
  const edited = fields(o.edited, 'edited');
  if (bad.length) throw new LocError('invalid values in {fields}', { fields: `${bad.slice(0, 6).join(', ')}${bad.length > 6 ? ', …' : ''}` });

  const warnings = [];
  // Fields added later (optional) get their neutral default silently: older specs stay valid.
  const missing = FIELDS.filter((f) => !f.optional && !(f.key in loaded)).map((f) => f.key);
  if (missing.length) warnings.push(msg('The spec lacks {fields}: defaults are used.', { fields: missing.join(', ') }));
  if (unknown) warnings.push(msg('Unknown fields ignored: {n}.', { n: unknown }));

  const name = cleanText(o.name, 'Imported');
  const src = isObj(o.source) ? o.source : {};
  const ref = isObj(o.reference) ? o.reference : null;
  const refOk = ref && Number.isInteger(ref.params) && ref.params > 0 && ref.params <= 1e14;
  return {
    orig: normalizeArch({ ...loaded, name }),
    arch: normalizeArch({ ...loaded, ...edited, name }),
    kind: KINDS.includes(src.kind) ? src.kind : 'spec',
    repo: typeof src.repo === 'string' && REPO.test(src.repo) ? src.repo : null,
    hf_params: refOk ? ref.params : null,
    count_src: refOk && ref.source === 'gguf' ? 'gguf' : null,
    hf_note: refOk ? cleanText(ref.note, null, 400) : null,
    warnings,
  };
}

// Pasted text -> { kind: 'spec', model } or { kind: 'config', config }.
export function readPasted(text) {
  if (typeof text !== 'string' || !text.trim()) throw new LocError('the clipboard is empty');
  if (text.length > MAX_PASTE) throw new LocError('the text is larger than 1 MiB');
  let o;
  try { o = JSON.parse(text); } catch { throw new LocError('the text is not valid JSON'); }
  if (isObj(o) && o.format === SPEC_FORMAT) return { kind: 'spec', model: importSpec(o) };
  if (isObj(o) && (o.model_type || o.hidden_size || o.n_embd || o.d_model || isObj(o.text_config))) return { kind: 'config', config: o };
  throw new LocError('this is neither an llm-arch model spec nor a Hugging Face config.json');
}
