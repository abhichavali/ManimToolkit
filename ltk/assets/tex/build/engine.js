// LTK's math engine: MathJax 3 TeX input + SVG output on the lite DOM, flattened to a glyph list.
const {mathjax} = require('mathjax-full/js/mathjax.js');
const {TeX} = require('mathjax-full/js/input/tex.js');
const {SVG} = require('mathjax-full/js/output/svg.js');
const {liteAdaptor} = require('mathjax-full/js/adaptors/liteAdaptor.js');
const {RegisterHTMLHandler} = require('mathjax-full/js/handlers/html.js');
const {SVGWrapper} = require('mathjax-full/js/output/svg/Wrapper.js');
const TexParser = require('mathjax-full/js/input/tex/TexParser.js').default;
const TexErr = require('mathjax-full/js/input/tex/TexError.js').default;
const {Configuration} = require('mathjax-full/js/input/tex/Configuration.js');
const {CommandMap, MacroMap} = require('mathjax-full/js/input/tex/SymbolMap.js');
const {MapHandler} = require('mathjax-full/js/input/tex/MapHandler.js');
const BaseMethods = require('mathjax-full/js/input/tex/base/BaseMethods.js').default;
const NewcommandUtil = require('mathjax-full/js/input/tex/newcommand/NewcommandUtil.js').default;
const {SVGTextNode} = require('mathjax-full/js/output/svg/Wrappers/TextNode.js');
const {SVGmtext} = require('mathjax-full/js/output/svg/Wrappers/mtext.js');
const {SVGmtable} = require('mathjax-full/js/output/svg/Wrappers/mtable.js');
const Lengths = require('mathjax-full/js/util/lengths.js');
const Notation = require('mathjax-full/js/output/common/Notation.js');
for (const _ of [
  require('mathjax-full/js/input/tex/base/BaseConfiguration.js'),
  require('mathjax-full/js/input/tex/ams/AmsConfiguration.js'),
  require('mathjax-full/js/input/tex/amscd/AmsCdConfiguration.js'),
  require('mathjax-full/js/input/tex/bbox/BboxConfiguration.js'),
  require('mathjax-full/js/input/tex/boldsymbol/BoldsymbolConfiguration.js'),
  require('mathjax-full/js/input/tex/braket/BraketConfiguration.js'),
  require('mathjax-full/js/input/tex/cancel/CancelConfiguration.js'),
  require('mathjax-full/js/input/tex/cases/CasesConfiguration.js'),
  require('mathjax-full/js/input/tex/centernot/CenternotConfiguration.js'),
  require('mathjax-full/js/input/tex/color/ColorConfiguration.js'),
  require('mathjax-full/js/input/tex/configmacros/ConfigMacrosConfiguration.js'),
  require('mathjax-full/js/input/tex/empheq/EmpheqConfiguration.js'),
  require('mathjax-full/js/input/tex/enclose/EncloseConfiguration.js'),
  require('mathjax-full/js/input/tex/extpfeil/ExtpfeilConfiguration.js'),
  require('mathjax-full/js/input/tex/gensymb/GensymbConfiguration.js'),
  require('mathjax-full/js/input/tex/mathtools/MathtoolsConfiguration.js'),
  require('mathjax-full/js/input/tex/mhchem/MhchemConfiguration.js'),
  require('mathjax-full/js/input/tex/newcommand/NewcommandConfiguration.js'),
  require('mathjax-full/js/input/tex/textcomp/TextcompConfiguration.js'),
  require('mathjax-full/js/input/tex/textmacros/TextMacrosConfiguration.js'),
  require('mathjax-full/js/input/tex/unicode/UnicodeConfiguration.js'),
  require('mathjax-full/js/input/tex/upgreek/UpgreekConfiguration.js'),
  require('mathjax-full/js/input/tex/verb/VerbConfiguration.js'),
]) void _;

// --- grouping: \part{name}{...} and {{...}} -----------------------------------------------------
// The children are tagged and pushed one by one, so no TeX atom is created and spacing cannot change.
let partSeq = 0;
function pushPart(parser, name, src) {
  const mml = new TexParser(src, {...parser.stack.env}, parser.configuration).mml();
  if (!mml) return;
  const kids = mml.isInferred ? mml.childNodes.slice() : [mml];
  const id = ++partSeq;
  for (const k of kids) {
    k.setProperty('ltkPart', [[name, id]].concat(k.getProperty('ltkPart') || []));
    parser.Push(k);
  }
}
function isGroup(s) {                     // exactly one {...}
  if (s[0] !== '{') return false;
  for (let j = 0, depth = 0; j < s.length; j++) {
    if (s[j] === '\\') j++;
    else if (s[j] === '{') depth++;
    else if (s[j] === '}' && --depth === 0) return j === s.length - 1;
  }
  return false;
}
const Methods = {
  Part(parser, cs) {
    const name = parser.GetArgument(cs);
    pushPart(parser, name.trim(), parser.GetArgument(cs));
  },
  Open(parser, c) {
    if (parser.string.charAt(parser.i) === '{') {
      const start = parser.i;
      parser.i = start - 1;
      let body = '';
      try { body = parser.GetArgument('{'); } catch (e) { /* unbalanced: let MathJax report it */ }
      if (isGroup(body)) {
        let name = body;
        while (isGroup(name)) name = name.slice(1, -1).trim();
        pushPart(parser, name, body.slice(1, -1));
        return;
      }
      parser.i = start;
    }
    BaseMethods.Open(parser, c);
  },
};
new CommandMap('ltk-macros', {part: 'Part'}, Methods);
new MacroMap('ltk-special', {'{': 'Open'}, Methods);
Configuration.create('ltk', {handler: {macro: ['ltk-macros'], character: ['ltk-special']}, priority: 1});

// --- error positions ----------------------------------------------------------------------------
const parse0 = TexParser.prototype.Parse;
TexParser.prototype.Parse = function () {
  try { return parse0.call(this); }
  catch (e) { if (e instanceof TexErr && !e.at) e.at = [this.string, this.i]; throw e; }
};

const push0 = TexParser.prototype.Push;
TexParser.prototype.Push = function (x) {
  try { return push0.call(this, x); }
  catch (e) { if (e instanceof TexErr && !e.at) e.at = [this.string, this.i]; throw e; }
};

// --- element -> wrapper links -------------------------------------------------------------------
let root = null;
const create0 = SVGWrapper.prototype.createSVGnode;
SVGWrapper.prototype.createSVGnode = function (parent) {
  const el = create0.call(this, parent);
  el.wrap = this;
  if (this.node.kind === 'math') root = this;
  return el;
};

// --- \text{...}: ligatures and kerning, which MathJax leaves out -----------------------------------
const TEXT = require('./textdata.json');
for (const v in TEXT) {
  const k = {};
  for (const a in TEXT[v].kern) for (const n in TEXT[v].kern[a]) for (const b of TEXT[v].kern[a][n]) k[a.charCodeAt(0) * 65536 + b.charCodeAt(0)] = n / 1000;
  TEXT[v].pairs = k;
}
const LIGS = [['ffi', 0xFB03], ['ffl', 0xFB04], ['ff', 0xFB00], ['fi', 0xFB01], ['fl', 0xFB02]];
const isText = w => w.parent.node.kind === 'mtext' && TEXT[w.parent.variant];
const TN = SVGTextNode.prototype, bbox0 = TN.computeBBox, remap0 = Object.getPrototypeOf(TN).remappedText;
TN.remappedText = function (text, variant) {
  if (isText(this)) for (const [s, c] of LIGS) text = text.split(s).join(String.fromCodePoint(c));
  return remap0.call(this, text, variant);
};
const kernOf = (t, a, b) => (a && t.pairs[a * 65536 + b]) || 0;
TN.computeBBox = function (bbox, re) {
  bbox0.call(this, bbox, re);
  const t = isText(this);
  if (!t) return;
  let prev = 0;
  for (const n of this.remappedText(this.node.getText(), this.parent.variant)) { bbox.w += kernOf(t, prev, n); prev = n; }
};
const placeChar0 = SVGWrapper.prototype.placeChar;
TN.placeChar = function (n, x, y, parent, variant) {   // the caller adds the returned width to x
  const t = isText(this);
  if (!t) return placeChar0.call(this, n, x, y, parent, variant);
  if (x === 0) this._prev = 0;
  const k = kernOf(t, this._prev, n);
  this._prev = n;
  return k + placeChar0.call(this, n, x + k, y, parent, variant);
};
const getVariant0 = SVGmtext.prototype.getVariant;
SVGmtext.prototype.getVariant = function () {          // \textit is text italic, not math italic
  getVariant0.call(this);
  if (this.variant === 'italic') this.variant = '-tex-mathit';
};

// Equation tags: no page-width nested <svg>; layout() puts them beside the formula.
const labels0 = SVGmtable.prototype.handleLabels;
SVGmtable.prototype.handleLabels = function (svg, parent, dx) {
  this.isTop = false;
  this.adaptor.removeAttribute(this.labels, 'transform');
  labels0.call(this, svg, parent, dx);
};

// --- LaTeX's 0.4pt rules (MathJax thickens them for screens) ----------------------------------------
Lengths.MATHSPACE.medium = .04;
Notation.THICKNESS = .04;

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const tex = new TeX({
  packages: ['base', 'ams', 'amscd', 'bbox', 'boldsymbol', 'braket', 'cancel', 'cases', 'centernot', 'color',
    'configmacros', 'empheq', 'enclose', 'extpfeil', 'gensymb', 'mathtools', 'mhchem', 'newcommand', 'textcomp',
    'textmacros', 'unicode', 'upgreek', 'verb', 'ltk'],
  formatError: (jax, err) => { throw err; },
  tags: 'none',
  macros: {
    bm: ['\\boldsymbol{#1}', 1], R: '\\mathbb{R}', N: '\\mathbb{N}', Z: '\\mathbb{Z}', Q: '\\mathbb{Q}', C: '\\mathbb{C}',
    mathds: ['\\mathbb{#1}', 1], cfrac: ['{\\displaystyle\\frac{\\strut #2}{#3}}', 3, ''], degree: '{^\\circ}', abs: ['\\left|#1\\right|', 1], norm: ['\\left\\|#1\\right\\|', 1],
  },
});
const svg = new SVG({fontCache: 'none', mtextInheritFont: false, merrorInheritFont: false});
svg.font.params.rule_thickness = .04;
for (const v in TEXT) for (const c in TEXT[v].lig) svg.font.defineChars(v, {[c]: TEXT[v].lig[c].slice(0, 3).concat([{p: TEXT[v].lig[c][3]}])});
const doc = mathjax.document('', {InputJax: tex, OutputJax: svg});

function resetMacros() {
  for (const n of [NewcommandUtil.NEW_COMMAND, NewcommandUtil.NEW_DELIMITER, NewcommandUtil.NEW_ENVIRONMENT, 'ams-declare-ops']) {
    const m = tex.parseOptions.handlers.retrieve(n);
    if (m && m.map) m.map.clear();
  }
}

// --- geometry -----------------------------------------------------------------------------------
const ID = [1, 0, 0, 1, 0, 0];
const mul = (a, b) => [a[0] * b[0] + a[2] * b[1], a[1] * b[0] + a[3] * b[1], a[0] * b[2] + a[2] * b[3],
  a[1] * b[2] + a[3] * b[3], a[0] * b[4] + a[2] * b[5] + a[4], a[1] * b[4] + a[3] * b[5] + a[5]];
const TRANSFORMS = new Map();
function parseTransform(s) {
  let m = ID;
  const re = /(\w+)\s*\(([^)]*)\)/g;
  let t;
  while ((t = re.exec(s))) {
    const v = t[2].trim().split(/[\s,]+/).map(Number);
    if (t[1] === 'translate') m = mul(m, [1, 0, 0, 1, v[0], v[1] || 0]);
    else if (t[1] === 'scale') m = mul(m, [v[0], 0, 0, v.length > 1 ? v[1] : v[0], 0, 0]);
    else if (t[1] === 'matrix') m = mul(m, v);
    else if (t[1] === 'rotate') {
      const a = v[0] * Math.PI / 180, c = Math.cos(a), n = Math.sin(a), x = v[1] || 0, y = v[2] || 0;
      m = mul(m, mul([1, 0, 0, 1, x, y], mul([c, n, -n, c, 0, 0], [1, 0, 0, 1, -x, -y])));
    } else throw new Error('transform ' + t[1]);
  }
  return m;
}
// Any SVG path -> list of [op, ...coords] with only M L Q C Z, absolute.
function parsePath(d) {
  const out = [];
  const tok = d.match(/[A-Za-z]|-?(?:\d+\.?\d*|\.\d+)(?:e-?\d+)?/g) || [];
  let i = 0, op = '', x = 0, y = 0, sx = 0, sy = 0, qx = 0, qy = 0, prev = '';
  const num = () => Number(tok[i++]);
  while (i < tok.length) {
    if (/[A-Za-z]/.test(tok[i])) op = tok[i++];
    const rel = op === op.toLowerCase(), U = op.toUpperCase(), bx = rel ? x : 0, by = rel ? y : 0;
    if (U === 'Z') { out.push(['Z']); x = sx; y = sy; }
    else if (U === 'M') { x = bx + num(); y = by + num(); sx = x; sy = y; out.push(['M', x, y]); op = rel ? 'l' : 'L'; }
    else if (U === 'L') { x = bx + num(); y = by + num(); out.push(['L', x, y]); }
    else if (U === 'H') { x = bx + num(); out.push(['L', x, y]); }
    else if (U === 'V') { y = by + num(); out.push(['L', x, y]); }
    else if (U === 'Q') { qx = bx + num(); qy = by + num(); x = bx + num(); y = by + num(); out.push(['Q', qx, qy, x, y]); }
    else if (U === 'T') {
      if (prev === 'Q' || prev === 'T') { qx = 2 * x - qx; qy = 2 * y - qy; } else { qx = x; qy = y; }
      x = bx + num(); y = by + num(); out.push(['Q', qx, qy, x, y]);
    } else if (U === 'C') {
      const a = bx + num(), b = by + num(), c = bx + num(), e = by + num();
      x = bx + num(); y = by + num(); out.push(['C', a, b, c, e, x, y]);
    } else throw new Error('path op ' + op);
    prev = U;
  }
  return out;
}
const PARSED = new Map();
const parsed = d => { let p = PARSED.get(d); if (!p) PARSED.set(d, p = parsePath(d)); return p; };
const rectPath = (x, y, w, h) => [['M', x, y], ['L', x + w, y], ['L', x + w, y + h], ['L', x, y + h], ['Z']];
function linePath(x1, y1, x2, y2, t) {
  const L = Math.hypot(x2 - x1, y2 - y1) || 1, nx = -(y2 - y1) / L * t / 2, ny = (x2 - x1) / L * t / 2;
  return [['M', x1 - nx, y1 - ny], ['L', x2 - nx, y2 - ny], ['L', x2 + nx, y2 + ny], ['L', x1 + nx, y1 + ny], ['Z']];
}
function dashed(x1, y1, x2, y2, t, dash) {
  const L = Math.hypot(x2 - x1, y2 - y1), n = Math.max(1, Math.round((L / dash + 1) / 2)), u = L / (2 * n - 1);
  let out = [];
  for (let k = 0; k < n; k++) {
    const a = 2 * k * u / L, b = (2 * k + 1) * u / L;
    out = out.concat(linePath(x1 + (x2 - x1) * a, y1 + (y2 - y1) * a, x1 + (x2 - x1) * b, y1 + (y2 - y1) * b, t));
  }
  return out;
}
// clip = [x0, y0, x1, y1] in the path's own coordinates before m. Only used on extenders, which are
// extrusions along the clipped axis, so clamping the points is an exact clip.
function place(cmds, m, clip) {
  const flip = m[0] * m[3] - m[1] * m[2] < 0;
  return {cmds: cmds.map(c => {
    const o = [c[0]];
    for (let i = 1; i < c.length; i += 2) {
      let x = c[i], y = c[i + 1];
      if (clip) { x = Math.min(clip[2], Math.max(clip[0], x)); y = Math.min(clip[3], Math.max(clip[1], y)); }
      o.push(m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]);
    }
    return o;
  }), flip};
}

// --- reading order and structure ----------------------------------------------------------------
const SCRIPT = {msub: ['', 'sub'], msup: ['', 'sup'], msubsup: ['', 'sub', 'sup'],
  munder: ['', 'sub'], mover: ['', 'sup'], munderover: ['', 'sub', 'sup']};
let ids = new Map();
const nid = w => { let i = ids.get(w); if (i === undefined) ids.set(w, i = ids.size); return i; };
// Returns {key: sort key, ctx: [[nodeId, slot]...]} for things drawn by wrapper w.
function where(w) {
  if (w._at) return w._at;
  const p = w.parent;
  if (!p) return (w._at = {key: [], ctx: [], parts: [], fill: null});
  const up = where(p), kind = p.node.kind, kids = p.childNodes || [];
  let idx = kids.indexOf(w), slot = '';
  if (SCRIPT[kind]) {
    // MathJax keeps [base, sub, sup] for the MathML child order
    const j = p.node.childNodes.indexOf(w.node);
    if (j >= 0) idx = j;
    slot = SCRIPT[kind][idx] || '';
  } else if (kind === 'mfrac') {
    if (idx < 0) idx = 0.5, slot = 'bar'; else slot = idx ? 'den' : 'num';
  } else if (kind === 'msqrt' || kind === 'mroot') {
    if (idx === p.surd) idx = -1, slot = 'surd';
    else if (p.root != null && idx === p.root) idx = -2, slot = 'root';
    else idx = 0, slot = 'base';
  } else if (kind === 'mtable') slot = 'row' + idx;
  else if (kind === 'mlabeledtr' && idx === 0) { idx = 1e6; slot = 'tag'; }
  else if (kind === 'mmultiscripts') slot = 's' + idx;
  else if (kind === 'menclose') slot = 'in';
  const parts = w.node && w.node.getProperty && w.node.getProperty('ltkPart');
  return (w._at = {key: up.key.concat([idx]), ctx: slot ? up.ctx.concat([[nid(p), slot]]) : up.ctx,
    parts: parts ? up.parts.concat(parts) : up.parts});
}
const cmp = (a, b) => {
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) { const d = (a[i] === undefined ? -1 : a[i]) - (b[i] === undefined ? -1 : b[i]); if (d) return d; }
  return 0;
};

const TOKENS = {mi: 1, mo: 1, mn: 1, mtext: 1, ms: 1};
function walk(el, m, wrap, st) {
  if (el.kind === '#text' || el.kind === '#comment') return;
  if (el.wrap) wrap = el.wrap;
  const at = el.attributes || {};
  if (at['data-bgcolor'] || at['data-hitbox'] || at['data-id-align'] || el.kind === 'title') return;
  if (at.transform) m = mul(m, parseTransform(at.transform));
  let color = st.color;
  if (at.fill && at.fill !== 'none' && at.fill !== 'currentColor') color = at.fill;
  else if (at.stroke && at.stroke !== 'none' && at.stroke !== 'currentColor') color = at.stroke;
  if (color !== st.color) st = {...st, color};
  const N = k => Number(at[k] || 0), style = at.style || '';
  const kind = wrap && wrap.node.kind;
  const emit = (cmds, code, extra) => {
    if (wrap && code !== null && code !== undefined && !(st.group && st.group === wrap._grp)) { wrap._n = (wrap._n || 0) + 1; wrap._grp = st.group; }
    if (!cmds.length) return;
    const {cmds: c, flip} = place(cmds, m, st.clip);
    st.out.push({cmds: c, flip, code, wrap, group: st.group, color: st.color, seq: st.out.length, pos: wrap ? (wrap._n || 1) - 1 : 0, ...extra});
  };
  const thick = dflt => {
    const s = /stroke-width:\s*([\d.]+)em/.exec(style);
    return s ? Number(s[1]) * 1000 : at['stroke-width'] ? parseFloat(at['stroke-width'])
      : at['stroke-thickness'] ? parseFloat(at['stroke-thickness']) : dflt;
  };
  switch (el.kind) {
    case 'path': {
      if (at['data-c'] === undefined) { // menclose outlines
        const c = parsed(at.d || '');
        if (at.fill === 'none') emit(c, null, {stroke: thick(40)}); else emit(c, null, {});
      } else emit(parsed(at.d || ''), st.code !== undefined ? st.code : parseInt(at['data-c'], 16), {});
      return;
    }
    case 'rect': {
      const x = N('x'), y = N('y'), w = N('width'), h = N('height');
      if (at['data-frame'] || at.fill === 'none') {
        const t = thick(40);
        const r = Math.min(N('rx'), w / 2, h / 2);
        if (r) emit(roundRect(x, y, w, h, r), null, {stroke: t});
        else emit(rectPath(x - t / 2, y - t / 2, w + t, h + t).concat(rectPath(x + t / 2, y + t / 2, w - t, h - t).slice(0, 4).reverse()
          .map((c, i) => [i ? 'L' : 'M', c[1], c[2]]), [['Z']]), null, {});
      } else emit(rectPath(x, y, w, h), null, {});
      return;
    }
    case 'line': {
      const t = thick(40), dash = at['stroke-dasharray'] || (/dashed|dotted/.test(at.class || '') ? '140' : '');
      const f = dash ? dashed : linePath;
      emit(f(N('x1'), N('y1'), N('x2'), N('y2'), t, parseFloat(String(dash).split(/[\s,]+/).pop()) || 140), null, {});
      return;
    }
    case 'polygon': {
      const p = (at.points || '').trim().split(/[\s,]+/).map(Number), c = [];
      for (let i = 0; i + 1 < p.length; i += 2) c.push([i ? 'L' : 'M', p[i], p[i + 1]]);
      emit(c.concat([['Z']]), null, {});
      return;
    }
    case 'ellipse': {
      const cx = N('cx'), cy = N('cy'), a = N('rx'), b = N('ry');
      emit(roundRect(cx - a, cy - b, 2 * a, 2 * b, a, b), null, {stroke: thick(40)});
      return;
    }
    case 'text': st.unknown.push([adaptor.textContent(el), (wrap && wrap.variant) || 'normal']); return;
    case 'svg': {
      if (at.viewBox && !at['data-table'] && !at['data-labels'] && at.width) {
        const [vx, vy, vw, vh] = at.viewBox.split(/\s+/).map(Number);
        m = mul(m, [1, 0, 0, 1, N('x') - vx, N('y') - vy]);
        // the clip applies in the scaled child's coordinates: undo the child's scale
        const g = el.children[0], s = parseTransform((g.attributes || {}).transform || '');
        st = {...st, clip: [vx / s[0], vy / s[3], (vx + vw) / s[0], (vy + vh) / s[3]]};
      }
      break;
    }
    case 'g': {
      if (at['data-c'] !== undefined && st.code === undefined) st = {...st, code: parseInt(at['data-c'], 16), group: ++groupSeq};
      break;
    }
  }
  for (const c of el.children || []) walk(c, m, wrap, st);
}
let groupSeq = 0;
function roundRect(x, y, w, h, rx, ry) {
  if (ry === undefined) ry = rx;
  const k = 0.5522847, X = x + w, Y = y + h, a = rx * (1 - k), b = ry * (1 - k);
  return [['M', x + rx, y], ['L', X - rx, y], ['C', X - a, y, X, y + b, X, y + ry], ['L', X, Y - ry],
    ['C', X, Y - b, X - a, Y, X - rx, Y], ['L', x + rx, Y], ['C', x + a, Y, x, Y - b, x, Y - ry], ['L', x, y + ry],
    ['C', x, y + b, x + a, y, x + rx, y], ['Z']];
}

const r4 = v => { const s = Math.round(v * 1e5) / 1e5; return s === 0 ? 0 : s; };
function pathString(cmds) {
  let s = '';
  for (const c of cmds) { s += c[0]; for (let i = 1; i < c.length; i++) s += (i > 1 ? ' ' : '') + r4(c[i] / 1000); }
  return s;
}

function bounds(cmds) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity, x = 0, y = 0;
  const add = (a, b) => { if (a < x0) x0 = a; if (a > x1) x1 = a; if (b < y0) y0 = b; if (b > y1) y1 = b; };
  for (const c of cmds) {
    if (c[0] === 'Z') continue;
    const n = c.length, X = c[n - 2], Y = c[n - 1];
    add(X, Y);
    if (c[0] === 'Q') {
      for (const [p, q, r, h] of [[x, c[1], X, 1], [y, c[2], Y, 0]]) {
        const t = (p - q) / (p - 2 * q + r);
        if (t > 0 && t < 1) { const v = (1 - t) * (1 - t) * p + 2 * t * (1 - t) * q + t * t * r; h ? add(v, Y) : add(X, v); }
      }
    } else if (c[0] === 'C') {
      for (const [p, q, r, s, h] of [[x, c[1], c[3], X, 1], [y, c[2], c[4], Y, 0]]) {
        const A = -p + 3 * q - 3 * r + s, B = 2 * (p - 2 * q + r), C = q - p, D = B * B - 4 * A * C;
        const ts = Math.abs(A) < 1e-9 ? [-C / B] : D >= 0 ? [(-B + Math.sqrt(D)) / (2 * A), (-B - Math.sqrt(D)) / (2 * A)] : [];
        for (const t of ts) if (t > 0 && t < 1) {
          const u = 1 - t, v = u * u * u * p + 3 * u * u * t * q + 3 * u * t * t * r + t * t * t * s; h ? add(v, Y) : add(X, v);
        }
      }
    }
    x = X; y = Y;
  }
  return [r4(x0 / 1000), r4(y0 / 1000), r4(x1 / 1000), r4(y1 / 1000)];
}

function variantStyle(w) {
  const v = (w && w.variant) || 'normal';
  return v.replace(/^-(smallop|largeop|size3|size4|tex-variant)$/, 'normal').replace(/^-tex-/, '').replace(/^mathit$/, 'italic');
}

function layout(src, display) {
  resetMacros();
  tex.reset();
  ids = new Map(); partSeq = 0; root = null;
  const node = doc.convert(src, {display: !!display, em: 16, ex: 16 * svg.font.params.x_height, containerWidth: 16 * 24});
  const top = adaptor.childNodes(node).filter(n => n.kind === 'svg')[0];
  const g = adaptor.childNodes(top).filter(n => n.kind === 'g')[0]; // the y-flip group: skip its matrix
  const st = {out: [], unknown: [], color: null, group: 0};
  for (const c of g.children) walk(c, ID, null, st);
  if (st.unknown.length) return {unknown: st.unknown};
  const b = root.getOuterBBox();

  // merge pieces of one symbol: stretched operators, composed characters, negated relations
  const glyphs = [], byWrap = new Map();
  for (const o of st.out) {
    const w = o.wrap, k = w ? w.node.kind : '';
    const isRule = o.code === null || o.code === undefined;
    const stretched = !isRule && k === 'mo' && w.stretch && w.stretch.dir && w.size < 0;
    const combining = o.code >= 0x300 && o.code < 0x370;
    const key = stretched ? w : null;
    let into = key && byWrap.get(key);
    if (!into && o.group) into = glyphs.find(q => q.o.group === o.group);
    if (!into && combining && k === 'mo') into = glyphs.filter(q => q.o.wrap === w).pop();
    if (into) { into.pieces.push(o); continue; }
    const rec = {o, pieces: [o], code: isRule ? null : stretched ? w.getText().codePointAt(0) : o.code};
    if (key) byWrap.set(key, rec);
    glyphs.push(rec);
  }
  const toks = new Map(), parts = [];
  const recs = glyphs.map(q => {
    const w = q.o.wrap, a = where(w), kind = w.node.kind;
    let key = a.key, ctx = a.ctx, slot = '';
    if (q.code === null && !TOKENS[kind]) {
      let i = 1e5;
      if (kind === 'mfrac') i = 0.5, slot = 'bar';
      else if (kind === 'msqrt' || kind === 'mroot') i = -0.5, slot = 'bar';
      else slot = 'line';
      key = key.concat([i]); ctx = ctx.concat([[nid(w), slot]]);
    }
    if (q.code === 0x2015 && kind === 'mo') {         // \overline, \underline: LaTeX's rule, not a stretched macron
      const b = bounds([].concat(...q.pieces.map(p => p.cmds))).map(v => v * 1000), up = b[1] > 0;
      q.pieces = [{cmds: rectPath(b[0], up ? b[1] : b[3] - 40, b[2] - b[0], 40)}];
    }
    let cmds = [];
    for (const p of q.pieces) cmds = cmds.concat(p.cmds);
    let tok = toks.get(w); if (tok === undefined) toks.set(w, tok = toks.size);
    return {pieces: q.pieces.length > 1 ? q.pieces.map(p => pathString(p.cmds)) : undefined, key: key.concat([1e3, q.o.seq]), c: q.code === null ? '' : String.fromCodePoint(q.code), cmds, ctx, tok, kind, pos: q.o.pos,
      style: variantStyle(w), parts: a.parts, color: q.o.color, n: q.pieces.length, stroke: q.o.stroke || 0,
      flip: q.o.flip};
  });
  recs.sort((p, q) => cmp(p.key, q.key));
  // \tag and percentage-width tables are placed against a page: bring them back next to the formula
  let width = b.w + b.L + b.R;
  const isTag = r => r.ctx.some(c => c[1] === 'tag');
  if (recs.length && (b.pwidth || recs.some(isTag))) {
    const box = rs => bounds([].concat(...rs.map(r => r.cmds))).map(v => v * 1000);
    const shift = (rs, dx) => { for (const r of rs) for (const c of r.cmds) for (let i = 1; i < c.length; i += 2) c[i] += dx; };
    const tags = recs.filter(isTag), body = recs.filter(r => !isTag(r));
    if (body.length) shift(body, -box(body)[0]);
    if (tags.length) shift(tags, (body.length ? box(body)[2] + 2000 : 0) - box(tags)[0]);
    width = box(recs)[2] / 1000;
  }
  return {w: r4(width), h: r4(b.h), d: r4(b.d), g: recs.map(r => ({c: r.c, p: pathString(r.cmds), b: bounds(r.cmds), x: r.ctx, t: r.tok, i: r.pos, k: r.kind,
    s: r.style, q: r.parts, col: r.color || undefined, n: r.pieces, st: r.stroke ? r4(r.stroke / 1000) : undefined}))};
}

globalThis.ltkAddGlyph = function (variant, code, h, d, w, path) {
  svg.font.defineChars(variant, {[code]: [h, d, w, {p: path}]});
  return 1;
};
globalThis.ltkMacros = function () {
  const names = new Set();
  for (const {item: m} of tex.parseOptions.handlers.get('macro')._configuration) if (m.map) for (const k of m.map.keys()) if (/^[A-Za-z]+$/.test(k)) names.add(k);
  return JSON.stringify([...names]);
};
globalThis.ltkTex = function (src, display) {
  try { return JSON.stringify(layout(src, display)); }
  catch (e) {
    if (e instanceof TexErr) return JSON.stringify({error: e.message, id: e.id, at: e.at || null});
    return JSON.stringify({error: 'internal: ' + e.message, id: 'Internal', stack: String(e.stack).slice(0, 1500)});
  }
};
