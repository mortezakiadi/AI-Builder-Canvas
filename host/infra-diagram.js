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
  const LINK_STYLE = { data: ["#94a3b8", ""], sync: ["#22d3ee", "6 4"], metric: ["#4ade80", "2 3"], security: ["#f87171", "5 3"], config: ["#c084fc", "3 3"], control: ["#fbbf24", "6 3"] };

  function wrap(text, n) {
    const words = String(text).split(/\s+/), out = []; let cur = "";
    words.forEach(w => { if ((cur + " " + w).trim().length > n) { if (cur) out.push(cur); cur = w; } else cur = (cur + " " + w).trim(); });
    if (cur) out.push(cur); return out;
  }

  function render(m) {
    let svg = "", under = "";
    const box = {};               // id -> {x,y,w,h}
    const t = (x, y, s, cls, anchor) => `<text x="${x}" y="${y}" class="${cls}"${anchor ? ` text-anchor="${anchor}"` : ""}>${esc(s)}</text>`;
    const iconImg = (x, y, sz, file) => `<image x="${x}" y="${y}" width="${sz}" height="${sz}" href="${ICON + file}"/>`;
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
        const mx = (x1 + x2) / 2 + ((k % 5) - 2) * 5;
        d = `M${x1},${y1} H${mx} V${y2} H${x2}`; mid = { x: mx, y: (y1 + y2) / 2 };
      } else {                                                  // one above the other: leave bottom/top
        const D = ca.y < cb.y, y1 = D ? a.y + a.h : a.y, y2 = D ? b.y : b.y + b.h;
        const x1 = Math.min(a.x + a.w - 10, Math.max(a.x + 10, cb.x)), x2 = Math.min(b.x + b.w - 10, Math.max(b.x + 10, ca.x));
        const my = (y1 + y2) / 2 + ((k % 5) - 2) * 4;
        d = `M${x1},${y1} V${my} H${x2} V${y2}`; mid = { x: (x1 + x2) / 2, y: my };
      }
      lines += `<path d="${d}" fill="none" stroke="${col}" stroke-width="1.5" ${dash ? `stroke-dasharray="${dash}"` : ""} marker-end="url(#ida)"><title>${esc(l.label)}</title></path>`
        + `<circle cx="${mid.x}" cy="${mid.y}" r="8" fill="#0b1220" stroke="${col}"/><text x="${mid.x}" y="${mid.y + 3.5}" class="id-num" text-anchor="middle">${k}</text>`;
      const nm = (id) => { const all2 = [...m.aws, ...m.external, ...m.addons, ...m.config, ...m.nodes, ...m.poolList]; const o = all2.find(x => x.id === id); return id === "pools" ? "the node pools" : id === "workloads" ? "the training and serving pods" : (o ? o.label : id); };
      legend.push(`<div><span class="id-k" style="border-color:${col};border-top-style:${dash ? "dashed" : "solid"}"></span><b>${k}</b> ${esc(nm(l.from))} → ${esc(nm(l.to))}: ${esc(l.label)}</div>`);
    });
    const keyHtml = Object.entries({ data: "data and files", sync: "weight sync", metric: "metrics", security: "identity and secrets", config: "configuration", control: "node scaling" })
      .map(([k2, v]) => `<span class="id-key"><span class="id-k" style="border-color:${LINK_STYLE[k2][0]};border-top-style:${LINK_STYLE[k2][1] ? "dashed" : "solid"}"></span>${v}</span>`).join("");
    return `<div class="id-wrap"><svg class="id-svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" xmlns="http://www.w3.org/2000/svg">
      <defs><marker id="ida" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#94a3b8"/></marker></defs>
      ${under}${lines}${svg}</svg></div>
      <div class="id-keys">${keyHtml}</div>
      <div class="id-legend"><b>Numbered connections</b>${legend.join("")}</div>
      <p class="dim" style="font-size:11px">Icons: AWS Architecture Icons; Kubernetes icon set (Apache-2.0 / CC-BY-4.0).</p>`;
  }
  return { render };
});
