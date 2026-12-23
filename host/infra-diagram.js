/* RL Post-Training Canvas — Kubernetes architecture diagram.
 * Draws the model from RLInfra.build as nested boundaries with official icons:
 * AWS Cloud > Region > EKS cluster > namespace > node pools > workloads.
 * Icons: AWS Architecture Icons (aws.amazon.com/architecture/icons) and the
 * Kubernetes icon set (github.com/kubernetes/community/tree/master/icons).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.RLInfraDiagram = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const ICON = "vendor/icons/";
  const KIND_ICON = { job: "k8s/job.svg", indexedjob: "k8s/job.svg", rayjob: "k8s/job.svg", deployment: "k8s/deploy.svg" };
  const KIND_NAME = { job: "Job", indexedjob: "Indexed Job", rayjob: "RayJob", deployment: "Deployment" };
  // One colour and dash per kind of connection. The colours are the defaults; the
  // diagram toolbar lets the reader change them, and they are kept in this browser.
  const KINDS = { data: "data and files", sync: "weight sync", metric: "metrics", security: "identity and secrets", config: "configuration", control: "node scaling" };
  const DASH = { data: "", sync: "7 4", metric: "2 3", security: "6 3", config: "3 3", control: "8 3 2 3" };
  const COLORS = {
    light: { data: "#2563eb", sync: "#0891b2", metric: "#16a34a", security: "#dc2626", config: "#9333ea", control: "#d97706" },
    dark: { data: "#93c5fd", sync: "#22d3ee", metric: "#4ade80", security: "#f87171", config: "#c084fc", control: "#fbbf24" },
  };
  // Everything the diagram looks like is inside the SVG, so an exported file looks the same.
  const THEME = {
    light: { bg: "#ffffff", h: "#334155", frame: "#0f172a", cloud: "#475569", region: "#2563eb", eks: "#ea580c", ns: "#326ce5", gpu: "#059669", cpu: "#0284c7",
      card: "#f8fafc", cardStroke: "#cbd5e1", work: "#ffffff", t: "#0f172a", s: "#475569", i: "#1e293b", m: "#64748b", tag: "#fef3c7", tagStroke: "#d97706", tagt: "#78350f",
      note: "#0369a1", head: "#0f172a", num: "#0f172a", badge: "#ffffff", mono: "#ffffff", eksFill: "rgba(234,88,12,.04)", nsFill: "rgba(50,108,229,.05)", gpuFill: "rgba(5,150,105,.05)", cpuFill: "rgba(2,132,199,.05)" },
    dark: { bg: "#0b1220", h: "#cbd5e1", frame: "#e2e8f0", cloud: "#cbd5e1", region: "#60a5fa", eks: "#FF9900", ns: "#326ce5", gpu: "#34d399", cpu: "#38bdf8",
      card: "#1e293b", cardStroke: "#475569", work: "#1e293b", t: "#f1f5f9", s: "#cbd5e1", i: "#e2e8f0", m: "#cbd5e1", tag: "rgba(251,191,36,.16)", tagStroke: "#b45309", tagt: "#fde68a",
      note: "#7dd3fc", head: "#f8fafc", num: "#f1f5f9", badge: "#0b1220", mono: "#ffffff", eksFill: "rgba(255,153,0,.05)", nsFill: "rgba(50,108,229,.08)", gpuFill: "rgba(52,211,153,.07)", cpuFill: "rgba(56,189,248,.07)" },
  };
  function styleBlock(T) {
    return `<style>
      text { font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
      .id-h { fill: ${T.h}; font-size: 11px; font-weight: 700; } .id-frame { fill: ${T.frame}; font-size: 12px; font-weight: 700; }
      .id-cloud { fill: none; stroke: ${T.cloud}; stroke-width: 1.2; } .id-region { fill: none; stroke: ${T.region}; stroke-dasharray: 6 4; }
      .id-eks { fill: ${T.eksFill}; stroke: ${T.eks}; stroke-width: 1.5; } .id-ns { fill: ${T.nsFill}; stroke: ${T.ns}; stroke-dasharray: 6 4; }
      .id-pool { stroke-dasharray: 5 4; } .id-pool.gpu { fill: ${T.gpuFill}; stroke: ${T.gpu}; } .id-pool.cpu { fill: ${T.cpuFill}; stroke: ${T.cpu}; }
      .id-card { fill: ${T.card}; stroke: ${T.cardStroke}; } .id-work { fill: ${T.work}; stroke: ${T.gpu}; stroke-width: 1.4; }
      .id-work.deployment { stroke: ${T.cpu}; } .id-work.rayjob { stroke: #db2777; }
      .id-iconbg { fill: #ffffff; }
      .id-t { fill: ${T.t}; font-size: 11.5px; font-weight: 700; } .id-s { fill: ${T.s}; font-size: 9.5px; } .id-i { fill: ${T.i}; font-size: 10px; }
      .id-m { fill: ${T.m}; font-size: 9.5px; font-style: italic; } .id-tag { fill: ${T.tag}; stroke: ${T.tagStroke}; } .id-tagt { fill: ${T.tagt}; font-size: 9px; }
      .id-mono { fill: ${T.mono}; font-size: 10px; font-weight: 800; } .id-num { fill: ${T.num}; font-size: 9px; font-weight: 700; }
      .id-note { fill: ${T.note}; font-size: 9.5px; } .id-head { fill: ${T.head}; font-size: 10px; font-weight: 700; }
      .id-link path { stroke-width: 1.7; } .id-link.hl path { stroke-width: 3.2; } .id-link.dim { opacity: .12; } .id-link.off { display: none; }
      .id-link { cursor: pointer; }
    </style>`;
  }

  function wrap(text, n) {
    const words = String(text).split(/\s+/), out = []; let cur = "";
    words.forEach(w => { if ((cur + " " + w).trim().length > n) { if (cur) out.push(cur); cur = w; } else cur = (cur + " " + w).trim(); });
    if (cur) out.push(cur); return out;
  }

  function render(m, opts) {
    opts = opts || {};
    const theme = opts.theme === "dark" ? "dark" : "light", T = THEME[theme];
    const LINK_STYLE = Object.fromEntries(Object.keys(KINDS).map(k => [k, [(opts.colors || {})[k] || COLORS[theme][k], DASH[k]]]));
    const hidden = new Set(opts.hidden || []);
    let svg = "", under = "";
    const box = {};               // id -> {x,y,w,h}
    const t = (x, y, s, cls, anchor) => `<text x="${x}" y="${y}" class="${cls}"${anchor ? ` text-anchor="${anchor}"` : ""}>${esc(s)}</text>`;
    const iconImg = (x, y, sz, file) => `<rect x="${x - 1}" y="${y - 1}" width="${sz + 2}" height="${sz + 2}" rx="4" class="id-iconbg"/><image x="${x}" y="${y}" width="${sz}" height="${sz}" href="${(opts.iconData || {})[file] || ICON + file}"/>`;
    const mono = (x, y, sz, txt, col) => `<rect x="${x}" y="${y}" width="${sz}" height="${sz}" rx="6" fill="${col}"/><text x="${x + sz / 2}" y="${y + sz / 2 + 4}" class="id-mono" text-anchor="middle">${esc(txt)}</text>`;
    // small card: icon + two text lines
    const card = (o, x, y, w, col) => {
      const lines = wrap(o.sub || "", Math.floor((w - 50) / 5.6)).slice(0, 2);
      const h = 34 + lines.length * 12;
      box[o.id] = { x, y, w, h };
      svg += `<g><title>${esc(o.label + (o.sub ? ": " + o.sub : ""))}</title><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" class="id-card"/>`
        + (o.icon ? iconImg(x + 8, y + 8, 28, o.icon) : mono(x + 8, y + 8, 28, o.mono || "?", col || "#475569"))
        + t(x + 44, y + 20, o.label, "id-t") + lines.map((l, i) => t(x + 44, y + 33 + i * 12, l, "id-s")).join("") + "</g>";
      return h;
    };
    const frame = (x, y, w, h, label, cls, iconFile) => {
      under += `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="10" class="${cls}"/>`
        + (iconFile ? iconImg(x, y, 24, iconFile) : "") + t(x + (iconFile ? 30 : 10), y + 16, label, "id-frame");
    };

    // ---- left: outside AWS
    const LX = 20, LW = 190;
    let ly = 46;
    svg += t(LX, 30, "Outside AWS", "id-h");
    (m.external || []).forEach(o => { ly += card(o, LX, ly, LW, "#334155") + 12; });

    // ---- AWS cloud and region
    const AX = LX + LW + 30, AY = 16;
    let ay = AY + 54;
    const SX = AX + 18, SW = 200;
    (m.aws || []).forEach(o => { ay += card(o, SX, ay, SW) + 14; });

    // ---- EKS cluster
    const CX = SX + SW + 30, CY = AY + 44;
    let cy = CY + 36;
    // add-ons row
    const AOW = 168;
    svg += t(CX + 14, cy + 4, "Cluster add-ons", "id-h");
    cy += 12;
    let ax = CX + 14, rowH = 0;
    const aoPerRow = Math.max(3, Math.floor((Math.max(1, m.poolList.length) * 318 + 10) / AOW));
    (m.addons || []).forEach((o, i) => {
      if (i && i % aoPerRow === 0) { cy += rowH + 10; ax = CX + 14; rowH = 0; }
      rowH = Math.max(rowH, card(o, ax, cy, AOW - 8, "#7c3aed")); ax += AOW;
    });
    cy += rowH + 22;
    // namespace
    const NX = CX + 14, NY = cy;
    let ny = NY + 30;
    const CFW = 156;
    let cx = NX + 14; rowH = 0;
    const perRow = Math.max(3, Math.min(7, (m.poolList.length * 300 + 40) / CFW | 0));
    (m.config || []).forEach((o, i) => {
      if (i && i % perRow === 0) { ny += rowH + 10; cx = NX + 14; rowH = 0; }
      rowH = Math.max(rowH, card(o, cx, ny, CFW - 8)); cx += CFW;
    });
    ny += rowH + 24;
    // node pools with their workloads
    const PW = 300;
    let px = NX + 14, poolBottom = ny;
    const workloadsOf = (p) => m.nodes.filter(n => p.gpu ? (n.group === "gpu" && (n.family || p.family) === p.family) : n.group === "cpu");
    const poolBoxes = [];
    m.poolList.forEach(p => {
      const top = ny;
      let wy = top + 52;
      workloadsOf(p).forEach(n => {
        const x = px + 14, w = PW - 28;
        const subL = wrap(n.sub || "", 44), tags = (n.placement || []), mounts = n.mounts || [];
        const ins = (n.inside || []).flatMap(it => typeof it === "string" ? [{ l: "• " + it, c: "id-i" }]
          : [{ l: "• " + it.t, c: "id-i" }, ...(it.note ? [{ l: "   → " + it.note, c: "id-note" }] : [])]);
        if (n.heading && ins.length) ins.unshift({ l: n.heading, c: "id-head" });
        const mL = mounts.length ? wrap("mounts: " + mounts.join(" · "), 50) : [];
        const h = 40 + subL.length * 12 + (ins.length ? 6 + ins.length * 13 : 0) + (tags.length ? 8 + tags.length * 15 : 0) + (mL.length ? 6 + mL.length * 12 : 0);
        box[n.id] = { x, y: wy, w, h };
        let g = `<g><title>${esc(n.label)}</title><rect x="${x}" y="${wy}" width="${w}" height="${h}" rx="9" class="id-work ${esc(n.kind)}"/>`
          + iconImg(x + 8, wy + 8, 26, KIND_ICON[n.kind] || "k8s/pod.svg") + iconImg(x + w - 30, wy + 8, 22, "k8s/pod.svg")
          + t(x + 40, wy + 20, n.label, "id-t") + subL.map((l, i) => t(x + 40, wy + 33 + i * 12, l, "id-s")).join("");
        let yy = wy + 36 + subL.length * 12;
        if (ins.length) { yy += 6; ins.forEach(l => { g += t(x + 14, yy + 4, l.l, l.c); yy += 13; }); }
        if (tags.length) { yy += 6; tags.forEach(l => { const tw = Math.min(w - 24, 10 + l.length * 5.4); g += `<rect x="${x + 12}" y="${yy - 6}" width="${tw}" height="13" rx="6" class="id-tag"/>` + t(x + 17, yy + 4, l, "id-tagt"); yy += 15; }); }
        if (mL.length) { yy += 6; mL.forEach(l => { g += t(x + 14, yy + 4, l, "id-m"); yy += 12; }); }
        svg += g + "</g>";
        wy += h + 12;
      });
      const h = Math.max(110, wy - top + 4);
      frame(px, top, PW, h, p.label, p.gpu ? "id-pool gpu" : "id-pool cpu", "k8s/node.svg");
      under += t(px + 30, top + 30, p.sub, "id-s") + t(px + 30, top + 42, p.taint, "id-s");
      poolBoxes.push({ x: px, y: top, w: PW, h });
      box["pool-" + p.family] = { x: px, y: top, w: PW, h };
      poolBottom = Math.max(poolBottom, top + h); px += PW + 18;
    });
    const nsW = Math.max(px - NX + 0, perRow * CFW + 28), nsH = poolBottom - NY + 16;
    frame(NX, NY, nsW, nsH, "Namespace rl-canvas", "id-ns", "k8s/ns.svg");
    const cW = Math.max(nsW + 28, Math.min(m.addons.length, aoPerRow) * AOW + 28), cH = NY + nsH + 16 - CY;
    frame(CX, CY, cW, cH, "Amazon EKS cluster", "id-eks", "aws/Arch_Amazon-Elastic-Kubernetes-Service_48.svg");
    const rW = CX + cW + 16 - (AX + 8), rH = Math.max(cH + 40, ay - AY - 20);
    frame(AX + 8, AY + 28, rW, rH, "Region us-west-2", "id-region", "aws/Region_32.svg");
    frame(AX, AY, rW + 16, rH + 38, "AWS Cloud", "id-cloud", "aws/AWS-Cloud-logo_32_Dark.svg");
    const W = AX + rW + 40, H = Math.max(AY + rH + 60, ly + 20);

    // ---- connections, numbered
    box.pools = poolBoxes.length ? { x: poolBoxes[0].x, y: poolBoxes[0].y, w: px - poolBoxes[0].x - 18, h: 50 } : null;
    box.workloads = box.pools;
    const all = [...(m.infraLinks || []), ...(m.links || [])];
    const seen = new Set(); const legend = []; let lines = "", k = 0;
    const center = (b) => ({ x: b.x + b.w / 2, y: b.y + b.h / 2 });
    all.forEach(l => {
      const a = box[l.from], b = box[l.to]; if (!a || !b) return;
      const key = l.from + ">" + l.to + ">" + l.label; if (seen.has(key)) return; seen.add(key); k++;
      const [col, dash] = LINK_STYLE[l.kind] || LINK_STYLE.data;
      const ca = center(a), cb = center(b);
      let d, mid;
      if (a.x + a.w < b.x - 4 || b.x + b.w < a.x - 4) {        // side by side: leave right/left side
        const L = ca.x < cb.x, x1 = L ? a.x + a.w : a.x, x2 = L ? b.x : b.x + b.w;
        const y1 = Math.min(a.y + a.h - 6, Math.max(a.y + 6, cb.y)), y2 = Math.min(b.y + b.h - 6, Math.max(b.y + 6, ca.y));
        const mx = (x1 + x2) / 2 + ((k % 9) - 4) * 6;
        d = `M${x1},${y1} H${mx} V${y2} H${x2}`; mid = { x: mx, y: (y1 + y2) / 2 };
      } else {                                                  // one above the other: leave bottom/top
        const D = ca.y < cb.y, y1 = D ? a.y + a.h : a.y, y2 = D ? b.y : b.y + b.h;
        const x1 = Math.min(a.x + a.w - 10, Math.max(a.x + 10, cb.x)), x2 = Math.min(b.x + b.w - 10, Math.max(b.x + 10, ca.x));
        const my = (y1 + y2) / 2 + ((k % 9) - 4) * 5;
        d = `M${x1},${y1} V${my} H${x2} V${y2}`; mid = { x: (x1 + x2) / 2, y: my };
      }
      const kind = LINK_STYLE[l.kind] ? l.kind : "data";
      lines += `<g class="id-link${hidden.has(kind) ? " off" : ""}" data-n="${k}" data-kind="${kind}"><title>${k}. ${esc(l.label)}</title><path d="${d}" fill="none" stroke="${col}" ${dash ? `stroke-dasharray="${dash}"` : ""} marker-end="url(#ida-${kind})"/>`
        + `<circle cx="${mid.x}" cy="${mid.y}" r="8" fill="${T.badge}" stroke="${col}" stroke-width="1.5"/><text x="${mid.x}" y="${mid.y + 3.5}" class="id-num" text-anchor="middle">${k}</text></g>`;
      const nm = (id) => { const all2 = [...m.aws, ...m.external, ...m.addons, ...m.config, ...m.nodes, ...m.poolList]; const o = all2.find(x => x.id === id); return id === "pools" ? "the node pools" : id === "workloads" ? "the training and serving pods" : (o ? o.label : id); };
      legend.push(`<div class="id-row" data-n="${k}" data-kind="${kind}"><span class="id-k" style="border-color:${col};border-top-style:${dash ? "dashed" : "solid"}"></span><b>${k}</b> ${esc(nm(l.from))} → ${esc(nm(l.to))}: ${esc(l.label)}</div>`);
    });
    const keyHtml = Object.entries(KINDS).map(([k2, v]) => `<label class="id-key${hidden.has(k2) ? " off" : ""}" title="Click the name to show or hide these lines; click the colour to change it">`
      + `<input type="color" data-color="${k2}" value="${LINK_STYLE[k2][0]}"><span class="id-k" style="border-color:${LINK_STYLE[k2][0]};border-top-style:${LINK_STYLE[k2][1] ? "dashed" : "solid"}"></span><span data-toggle="${k2}">${v}</span></label>`).join("");
    const markers = Object.keys(KINDS).map(k2 => `<marker id="ida-${k2}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${LINK_STYLE[k2][0]}"/></marker>`).join("");
    const svgText = `<svg class="id-svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">${styleBlock(T)}
      <defs>${markers}</defs><rect x="0" y="0" width="${W}" height="${H}" fill="${T.bg}"/>
      ${under}${lines}${svg}</svg>`;
    if (opts.svgOnly) return svgText;
    return `<div class="id-bar">
        <button data-zoom="in" title="Zoom in">＋</button><button data-zoom="out" title="Zoom out">－</button><button data-zoom="fit" title="Fit the whole diagram">Fit</button><button data-zoom="100" title="Actual size">100%</button>
        <span class="id-sep"></span><button data-theme="${theme === "light" ? "dark" : "light"}">${theme === "light" ? "Dark background" : "Light background"}</button>
        <button data-colors="reset" title="Back to the default colours">Default colours</button>
        <span class="id-sep"></span><button data-export="svg">Export SVG</button><button data-export="png">Export PNG</button>
        <span class="id-hint">Scroll to zoom, drag to move. Click a line, its number or a row below to highlight it.</span></div>
      <div class="id-wrap ${theme}" style="background:${T.bg}">${svgText}</div>
      <div class="id-keys">${keyHtml}</div>
      <div class="id-legend"><b>Numbered connections</b>${legend.join("")}</div>
      <p class="dim" style="font-size:11px">Icons: AWS Architecture Icons; Kubernetes icon set (Apache-2.0 / CC-BY-4.0).</p>`;
  }
  // ---------------------------------------------------------------- interaction
  // Zoom and pan change the SVG viewBox (so text stays sharp); highlight dims every other line.
  const PREF = "rlc-infra-diagram";
  function prefs() { try { return JSON.parse(localStorage.getItem(PREF) || "{}"); } catch (e) { return {}; } }
  function savePrefs(p) { try { localStorage.setItem(PREF, JSON.stringify(p)); } catch (e) { /* private mode */ } }
  function mount(el, m) {
    let p = prefs(), vb = null, picked = null;
    const draw = () => {
      el.innerHTML = render(m, { theme: p.theme, colors: (p.colors || {})[p.theme || "light"], hidden: p.hidden });
      const svg = el.querySelector(".id-svg"), wrap = el.querySelector(".id-wrap");
      const W = svg.viewBox.baseVal.width, H = svg.viewBox.baseVal.height;
      svg.removeAttribute("width"); svg.removeAttribute("height");
      svg.style.width = "100%"; svg.style.height = "100%";
      const fit = () => { vb = { x: 0, y: 0, w: W, h: H }; apply(); };
      const apply = () => svg.setAttribute("viewBox", `${vb.x} ${vb.y} ${vb.w} ${vb.h}`);
      const zoom = (f, cx, cy) => { const r = wrap.getBoundingClientRect(); const px = cx == null ? .5 : (cx - r.left) / r.width, py = cy == null ? .5 : (cy - r.top) / r.height;
        const nw = Math.min(W * 4, Math.max(W / 12, vb.w / f)), nh = nw * vb.h / vb.w; vb = { x: vb.x + (vb.w - nw) * px, y: vb.y + (vb.h - nh) * py, w: nw, h: nh }; apply(); };
      if (vb) apply(); else fit();
      wrap.addEventListener("wheel", (e) => { e.preventDefault(); zoom(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX, e.clientY); }, { passive: false });
      let drag = null;
      wrap.addEventListener("mousedown", (e) => { if (e.target.closest(".id-link")) return; drag = { x: e.clientX, y: e.clientY, vb: { ...vb } }; wrap.classList.add("grab"); });
      window.addEventListener("mouseup", () => { drag = null; wrap.classList.remove("grab"); }, { once: false });
      wrap.addEventListener("mousemove", (e) => { if (!drag) return; const r = wrap.getBoundingClientRect(); vb.x = drag.vb.x - (e.clientX - drag.x) * vb.w / r.width; vb.y = drag.vb.y - (e.clientY - drag.y) * vb.h / r.height; apply(); });
      el.querySelectorAll("[data-zoom]").forEach(b => b.onclick = () => { const z = b.dataset.zoom; if (z === "in") zoom(1.3); else if (z === "out") zoom(1 / 1.3); else if (z === "fit") fit();
        else { const r = wrap.getBoundingClientRect(); vb = { x: 0, y: 0, w: r.width, h: r.height }; apply(); } });
      const highlight = (n) => { picked = picked === n ? null : n;
        el.querySelectorAll(".id-link").forEach(g => { g.classList.toggle("hl", g.dataset.n === picked); g.classList.toggle("dim", !!picked && g.dataset.n !== picked); });
        el.querySelectorAll(".id-row").forEach(r => r.classList.toggle("on", r.dataset.n === picked)); };
      el.querySelectorAll(".id-link").forEach(g => g.onclick = (e) => { e.stopPropagation(); highlight(g.dataset.n); });
      el.querySelectorAll(".id-row").forEach(r => r.onclick = () => highlight(r.dataset.n));
      if (picked) { const n = picked; picked = null; highlight(n); }
      el.querySelectorAll("[data-toggle]").forEach(s => s.onclick = (e) => { e.preventDefault(); const k = s.dataset.toggle; const h = new Set(p.hidden || []); h.has(k) ? h.delete(k) : h.add(k); p.hidden = [...h]; savePrefs(p); draw(); });
      el.querySelectorAll("[data-color]").forEach(inp => inp.onchange = () => { const th = p.theme || "light"; p.colors = p.colors || {}; p.colors[th] = { ...(p.colors[th] || {}), [inp.dataset.color]: inp.value }; savePrefs(p); draw(); });
      el.querySelector("[data-colors]").onclick = () => { if (p.colors) delete p.colors[p.theme || "light"]; savePrefs(p); draw(); };
      el.querySelector("[data-theme]").onclick = (e) => { p.theme = e.target.dataset.theme; savePrefs(p); draw(); };
      el.querySelectorAll("[data-export]").forEach(b => b.onclick = () => exportAs(b.dataset.export, m, p, b));
    };
    draw();
  }
  // Export: icons are embedded as data URLs so the file shows them anywhere.
  async function exportAs(kind, m, p, btn) {
    const old = btn.textContent; btn.textContent = "Preparing…"; btn.disabled = true;
    try {
      const files = new Set(); const probe = render(m, { theme: p.theme, svgOnly: true });
      probe.replace(/href="vendor\/icons\/([^"]+)"/g, (_, f) => { files.add(f); return _; });
      const iconData = {};
      await Promise.all([...files].map(async f => { const r = await fetch(ICON + f); const b = await r.blob();
        iconData[f] = await new Promise(res => { const fr = new FileReader(); fr.onload = () => res(fr.result); fr.readAsDataURL(b); }); }));
      const svgText = render(m, { theme: p.theme, colors: (p.colors || {})[p.theme || "light"], hidden: p.hidden, iconData, svgOnly: true });
      const name = "rl-canvas-infrastructure";
      if (kind === "svg") return save(new Blob([svgText], { type: "image/svg+xml" }), name + ".svg");
      const img = new Image(); const url = URL.createObjectURL(new Blob([svgText], { type: "image/svg+xml" }));
      await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = url; });
      const scale = 2, c = document.createElement("canvas"); c.width = img.width * scale; c.height = img.height * scale;
      const ctx = c.getContext("2d"); ctx.scale(scale, scale); ctx.drawImage(img, 0, 0); URL.revokeObjectURL(url);
      await new Promise(res => c.toBlob(b => { save(b, name + ".png"); res(); }, "image/png"));
    } catch (e) { alert("Could not export the diagram: " + e.message); }
    finally { btn.textContent = old; btn.disabled = false; }
  }
  function save(blob, name) { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1500); }
  return { render, mount };
});
