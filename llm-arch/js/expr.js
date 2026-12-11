// Tiny arithmetic evaluator. Every value on the page is computed by evaluating
// the same formula string that is displayed, so the shown formula cannot drift
// from the computation.
//
// Grammar: + - · × * / ( ), numbers, identifiers, and the functions min, max, ceil, floor.

const FUNCS = { min: Math.min, max: Math.max, ceil: Math.ceil, floor: Math.floor };

function tokenize(src) {
  const out = [];
  let i = 0;
  while (i < src.length) {
    const c = src[i];
    if (/\s/.test(c)) { i++; continue; }
    if (/[0-9.]/.test(c)) {
      let j = i;
      while (j < src.length && /[0-9.]/.test(src[j])) j++;
      out.push({ t: 'num', v: parseFloat(src.slice(i, j)) });
      i = j;
      continue;
    }
    if (/[A-Za-z_]/.test(c)) {
      let j = i;
      while (j < src.length && /[A-Za-z0-9_]/.test(src[j])) j++;
      out.push({ t: 'id', v: src.slice(i, j) });
      i = j;
      continue;
    }
    if (c === '·' || c === '×' || c === '*') { out.push({ t: 'op', v: '*' }); i++; continue; }
    if (c === '−' || c === '-') { out.push({ t: 'op', v: '-' }); i++; continue; }
    if (c === '+' || c === '/') { out.push({ t: 'op', v: c }); i++; continue; }
    if (c === '(' || c === ')' || c === ',') { out.push({ t: c }); i++; continue; }
    throw new Error(`Unexpected "${c}" in formula: ${src}`);
  }
  return out;
}

export function evaluate(src, vars) {
  const toks = tokenize(src);
  let p = 0;
  const peek = () => toks[p];
  const take = (t) => {
    const tok = toks[p];
    if (!tok || (t && tok.t !== t)) throw new Error(`Bad formula near token ${p}: ${src}`);
    p++;
    return tok;
  };

  function expr() {
    let v = term();
    while (peek() && peek().t === 'op' && (peek().v === '+' || peek().v === '-')) {
      const op = take().v;
      const r = term();
      v = op === '+' ? v + r : v - r;
    }
    return v;
  }
  function term() {
    let v = factor();
    while (peek() && peek().t === 'op' && (peek().v === '*' || peek().v === '/')) {
      const op = take().v;
      const r = factor();
      v = op === '*' ? v * r : v / r;
    }
    return v;
  }
  function factor() {
    const tok = peek();
    if (!tok) throw new Error(`Unexpected end of formula: ${src}`);
    if (tok.t === 'op' && tok.v === '-') { take(); return -factor(); }
    if (tok.t === 'num') { take(); return tok.v; }
    if (tok.t === '(') { take(); const v = expr(); take(')'); return v; }
    if (tok.t === 'id') {
      take();
      if (peek() && peek().t === '(') {
        const fn = FUNCS[tok.v];
        if (!fn) throw new Error(`Unknown function ${tok.v} in: ${src}`);
        take('(');
        const args = [expr()];
        while (peek() && peek().t === ',') { take(); args.push(expr()); }
        take(')');
        return fn(...args);
      }
      if (!(tok.v in vars)) throw new Error(`Unknown symbol ${tok.v} in: ${src}`);
      const v = vars[tok.v];
      if (typeof v !== 'number' || Number.isNaN(v)) throw new Error(`Symbol ${tok.v} is not a number in: ${src}`);
      return v;
    }
    throw new Error(`Unexpected token in formula: ${src}`);
  }

  const v = expr();
  if (p !== toks.length) throw new Error(`Trailing tokens in formula: ${src}`);
  return v;
}

// Group digits with a narrow no-break space: 151936 -> "151 936".
export function fmtNum(v) {
  if (!Number.isFinite(v)) return String(v);
  // Beyond 1e21 JavaScript prints exponents anyway: keep it readable and explicit.
  if (Math.abs(v) >= 1e21) return v.toExponential(4).replace('e+', ' × 10^');
  const group = (digits) => digits.replace(/\B(?=(\d{3})+(?!\d))/g, '\u202f');
  if (Number.isInteger(v)) return (v < 0 ? '-' : '') + group(String(Math.abs(v)));
  // Large non-integers keep one decimal, so a substituted value is not silently rounded.
  if (Math.abs(v) >= 1e4) {
    const [int, frac] = Math.abs(v).toFixed(1).split('.');
    return (v < 0 ? '-' : '') + group(int) + (frac === '0' ? '' : `.${frac}`);
  }
  return String(Number(v.toPrecision(6)));
}

// The formula with every symbol replaced by its value.
export function substitute(src, vars) {
  return src.replace(/[A-Za-z_][A-Za-z0-9_]*/g, (id, offset) => {
    const next = src.slice(offset + id.length).trimStart()[0];
    if (id in FUNCS && next === '(') return id;
    return id in vars ? fmtNum(vars[id]) : id;
  });
}

// Symbols a formula uses (function names excluded).
export function symbolsOf(src) {
  return [...new Set(tokenize(src).filter((t) => t.t === 'id' && !(t.v in FUNCS)).map((t) => t.v))];
}
