/* RL Post-Training Canvas — lesson formulas.
 * Turns a lesson's [[piece]] markers into coloured, clickable KaTeX pieces and
 * its {{piece:words}} markers into matching coloured words.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.RLLesson = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // LaTeX for one line, with each piece wrapped so it can be coloured and clicked.
  function lineTex(line, parts) {
    return line.replace(/\[\[(\w+)\]\]/g, (m, id) => {
      const p = parts[id];
      if (!p) throw new Error("unknown piece " + id);
      const wrapped = `{\\htmlClass{fp fp-${id}}{\\textcolor{${p.color}}{${p.tex}}}}`;
      // Keep big operators (sum, product) as operators so their limits stack above and below.
      return /^\\(sum|prod)$/.test(p.tex) ? `\\mathop${wrapped}\\limits` : wrapped;
    });
  }
  function renderFormula(katex, lesson) {
    return (lesson.tex || []).map(line => katex.renderToString(lineTex(line, lesson.parts || {}), {
      displayMode: true, trust: (ctx) => ctx.command === "\\htmlClass", strict: false, throwOnError: true, output: "html",
    }));
  }
  // Plain text with {{id:words}} turned into coloured clickable spans.
  function renderWords(text, parts) {
    let out = "", last = 0;
    const re = /\{\{(\w+):([^}]*)\}\}/g;
    let m;
    while ((m = re.exec(text || ""))) {
      out += esc(text.slice(last, m.index));
      const p = parts[m[1]] || {};
      out += `<span class="fw fp-${m[1]}" data-piece="${m[1]}" style="color:${p.color || "inherit"};border-color:${p.color || "transparent"}">${esc(m[2])}</span>`;
      last = re.lastIndex;
    }
    return out + esc((text || "").slice(last));
  }
  function pieceTex(katex, p) {
    return katex.renderToString(`\\textcolor{${p.color}}{${p.tex}}`, { throwOnError: false, strict: false, output: "html" });
  }
  return { lineTex, renderFormula, renderWords, pieceTex };
});
