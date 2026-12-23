/* RL Post-Training Canvas: syntax colours for the files the canvas shows (YAML, shell,
 * Python, Dockerfile, .env, JSON, Markdown), with line numbers. No library: each
 * language is a short list of token rules tried in order at every position of a line.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.RLHighlight = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const esc = (s) => s.replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const SH_KW = "if|then|else|elif|fi|for|in|do|done|while|until|case|esac|function|return|exit|set|source|local|export|shift|break|continue|true|false";
  const SH_CMD = "aws|kubectl|eksctl|python3|python|git|tar|sed|awk|grep|echo|printf|mkdir|rm|cp|cd|cat|sleep|seq|tee|wc|tr|mktemp|command|accelerate|torchrun|vllm|nvidia-smi|docker|pip|exec|date|basename|dirname";
  const PY_KW = "and|as|assert|async|await|break|class|continue|def|del|elif|else|except|finally|for|from|global|if|import|in|is|lambda|nonlocal|not|or|pass|raise|return|try|while|with|yield|None|True|False";
  const PY_BI = "print|len|range|min|max|sum|open|list|dict|set|tuple|str|int|float|bool|isinstance|zip|enumerate|sorted|getattr|super|any|all|map|abs|round";
  const R = (re, cls) => ({ re: new RegExp(re, "y"), cls });
  const SH = [
    R("#.*", "c"), R("\"(?:[^\"\\\\]|\\\\.)*\"?", "s"), R("'[^']*'?", "s"),
    R("\\$\\{[^}]*\\}|\\$\\(|\\$[A-Za-z_][A-Za-z0-9_]*|\\$[0-9#?@*!$]", "v"),
    R(`\\b(?:${SH_KW})\\b`, "k"), R(`\\b(?:${SH_CMD})\\b`, "f"), R("\\s--?[A-Za-z][\\w-]*", "o"), R("\\b\\d+\\b", "n"),
  ];
  const LANGS = {
    yaml: [
      R("^---\\s*$", "k"), R("(?<=^|\\s)#.*", "c"), R("^(\\s*)(- )", "p"),
      R("(?:^|(?<=^\\s*(?:- )?))[\\w./@-]+(?=:(\\s|$))", "key"), R("\"(?:[^\"\\\\]|\\\\.)*\"", "s"), R("'[^']*'", "s"),
      R("\\b(?:true|false|null|yes|no)\\b", "k"), R("(?<=[:\\[,\\s])-?\\d+(?:\\.\\d+)?(?:Gi|Mi|m)?\\b", "n"), R("[|>][-+]?\\s*$", "p"),
    ],
    sh: SH,
    py: [
      R("#.*", "c"), R("[rfbu]{0,2}(\"\"\"|''')", "s3"), R("[rfbu]{0,2}\"(?:[^\"\\\\]|\\\\.)*\"", "s"), R("[rfbu]{0,2}'(?:[^'\\\\]|\\\\.)*'", "s"),
      R("@[\\w.]+", "f"), R("(?<=\\bdef\\s+|\\bclass\\s+)[A-Za-z_]\\w*", "f"), R(`\\b(?:${PY_KW})\\b`, "k"), R(`\\b(?:${PY_BI})\\b(?=\\()`, "f"),
      R("\\b\\d+(?:\\.\\d+)?(?:e-?\\d+)?\\b", "n"), R("[A-Za-z_]\\w*(?==[^=])", "key"),
    ],
    docker: [R("#.*", "c"), R("^(?:FROM|RUN|WORKDIR|ENTRYPOINT|CMD|COPY|ADD|ENV|ARG|EXPOSE|USER|LABEL)\\b", "k"), ...SH],
    env: [R("#.*", "c"), R("^[A-Z_][A-Z0-9_]*(?==)", "key"), R("(?<==).*", "s")],
    json: [R("\"(?:[^\"\\\\]|\\\\.)*\"(?=\\s*:)", "key"), R("\"(?:[^\"\\\\]|\\\\.)*\"", "s"), R("\\b(?:true|false|null)\\b", "k"), R("-?\\d+(?:\\.\\d+)?(?:[eE][-+]?\\d+)?", "n")],
    md: [R("^#{1,6} .*", "k"), R("^\\s*[-*] ", "p"), R("`[^`]*`", "s"), R("\\*\\*[^*]+\\*\\*", "key")],
  };
  function langOf(name) {
    const n = String(name || "").toLowerCase();
    if (/\.ya?ml$/.test(n)) return "yaml";
    if (/\.sh$/.test(n)) return "sh";
    if (/\.py$/.test(n)) return "py";
    if (/dockerfile$/.test(n)) return "docker";
    if (/\.env$/.test(n)) return "env";
    if (/\.json$/.test(n)) return "json";
    if (/\.md$/.test(n)) return "md";
    return null;
  }
  function line(text, rules) {
    let out = "", i = 0, plain = "";
    const flush = () => { if (plain) { out += esc(plain); plain = ""; } };
    while (i < text.length) {
      let hit = null;
      for (const r of rules) { r.re.lastIndex = i; const m = r.re.exec(text); if (m && m[0].length) { hit = { m: m[0], cls: r.cls }; break; } }
      if (!hit) { plain += text[i++]; continue; }
      flush();
      out += `<span class="hl-${hit.cls === "s3" ? "s" : hit.cls}">${esc(hit.m)}</span>`;
      i += hit.m.length;
      if (hit.cls === "s3") return { html: out, open: hit.m.slice(-3), rest: text.slice(i) };
    }
    flush();
    return { html: out };
  }
  // A YAML block scalar (args: - |) holds a shell script: colour it as shell.
  function html(text, name) {
    const lang = langOf(name);
    const lines = String(text).replace(/\n$/, "").split("\n");
    let pyOpen = null, blockIndent = -1;
    const body = lines.map((l, k) => {
      let h;
      if (!lang) h = esc(l);
      else if (lang === "py" && pyOpen) {
        const j = l.indexOf(pyOpen);
        if (j < 0) h = `<span class="hl-s">${esc(l)}</span>`;
        else { const rest = line(l.slice(j + 3), LANGS.py); h = `<span class="hl-s">${esc(l.slice(0, j + 3))}</span>` + rest.html; pyOpen = rest.open || null; }
      } else if (lang === "yaml" && blockIndent >= 0 && (l.trim() === "" || l.search(/\S/) > blockIndent)) {
        h = line(l, SH).html;
      } else {
        blockIndent = -1;
        let r = line(l, LANGS[lang]);
        if (lang === "py" && r.open) {
          // the opening quotes end this pass; colour the rest of the line until the closing quotes
          const j = r.rest.indexOf(r.open);
          if (j >= 0) { const more = line(r.rest.slice(j + 3), LANGS.py); h = r.html + `<span class="hl-s">${esc(r.rest.slice(0, j + 3))}</span>` + more.html; pyOpen = more.open || null; }
          else { h = r.html + `<span class="hl-s">${esc(r.rest)}</span>`; pyOpen = r.open; }
        } else h = r.html;
        if (lang === "yaml" && /[|>][-+]?\s*$/.test(l) && !/#/.test(l.replace(/"[^"]*"/g, ""))) blockIndent = l.search(/\S/);
      }
      return `<span class="hl-ln">${k + 1}</span>${h}`;
    });
    return body.join("\n");
  }
  return { html, langOf };
});
