const {TeXFont} = require('mathjax-full/js/output/svg/fonts/tex.js');
const o = {};
for (const v in TeXFont.defaultChars) { o[v] = {}; for (const c in TeXFont.defaultChars[v]) { const d = TeXFont.defaultChars[v][c]; if (d[3] && d[3].p) o[v][c] = [d[0], d[1], d[2], d[3].p]; } }
globalThis.dumped = JSON.stringify(o);
