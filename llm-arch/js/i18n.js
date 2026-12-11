// Interface language: English (default) or Polish. The key of every string is its English text,
// with {name} placeholders. Symbols, formulas, formal abbreviations (LoRA, GQA, MoE, KV cache),
// paper titles and established technical names stay as they are in both languages.

import { PL } from './i18n_pl.js';

let lang = 'en';
export const LANGS = ['en', 'pl'];
export const setLang = (l) => { lang = LANGS.includes(l) ? l : 'en'; };
export const getLang = () => lang;

const fill = (s, p) => (p ? s.replace(/\{(\w+)\}/g, (m, k) => (k in p ? String(p[k]) : m)) : s);

// Keys asked for in Polish but missing from the dictionary (checked by the tests and in the browser).
export const missing = new Set();

// Translate now.
export function t(en, params) {
  if (lang === 'pl' && !(en in PL)) missing.add(en);
  return fill(lang === 'pl' ? PL[en] ?? en : en, params);
}

// Translate when the dictionary has the text, else keep it (formula rules, names).
export const tMaybe = (s) => (lang === 'pl' && s != null && s in PL ? PL[s] : s);

// A message kept in state (warnings, errors, notes): translated each time it is shown, so switching
// the language also switches messages of models loaded before. JSON and `.en` give the English text.
export function msg(en, params) {
  params = params && { ...params }; // a snapshot: the caller may change its object afterwards
  return { en: fill(en, params), toString: () => t(en, params), toJSON() { return this.en; } };
}

// An error whose message is shown translated; `message` stays English (logs, tests).
export class LocError extends Error {
  constructor(en, params) {
    super(fill(en, params));
    this.msg = msg(en, params);
  }
}

// What to show for any caught error.
export const errText = (err) => err?.msg ?? msg('Unexpected error: {m}', { m: err?.message ?? String(err) });
