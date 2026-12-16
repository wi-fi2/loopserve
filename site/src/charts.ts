import { getJSON, int, ms, t, table, tableToggle, ENGINE_LABEL, type Summary } from "./data";

const COLOR: Record<string, string> = { loopserve: "var(--amber)", "loopserve-noprefix": "var(--rose)", hf: "var(--grey)" };

// Marker shapes, so colour is not the only signal.
function marker(kind: string, x: number, y: number, color: string) {
  if (kind === "loopserve") return `<circle cx="${x}" cy="${y}" r="5" fill="${color}"/>`;
  if (kind === "loopserve-noprefix") return `<rect x="${x - 4.5}" y="${y - 4.5}" width="9" height="9" fill="${color}"/>`;
  return `<path d="M${x} ${y - 6} L${x + 6} ${y + 4.5} L${x - 6} ${y + 4.5} Z" fill="${color}"/>`;
}

function niceMax(m: number) {
  const step = m > 600 ? 200 : 100;
  return Math.ceil(m / step) * step;
}

// Draws at the container's real width, so text stays legible on a phone, and redraws on resize.
function responsive(host: HTMLElement, draw: (w: number) => string) {
  const box = document.createElement("div");
  host.appendChild(box);
  let last = 0;
  const paint = () => {
    const w = Math.round(Math.min(860, Math.max(300, host.clientWidth)));
    if (Math.abs(w - last) < 24) return;
    last = w;
    box.innerHTML = draw(w);
  };
  paint();
  if ("ResizeObserver" in window) new ResizeObserver(paint).observe(host);
}

function legend(items: [string, string, string][]) {
  const shape = (k: string, c: string) => `<svg width="16" height="14" viewBox="0 0 16 14" aria-hidden="true">${marker(k, 8, 7, c)}</svg>`;
  return `<div class="legend">${items.map(([k, c, label]) => `<span>${shape(k, c)}${label}</span>`).join("")}</div>`;
}

function throughput(host: HTMLElement, d: Summary) {
  const rows = d.s2.filter((r) => r.workload === "agent");
  const concs = [...new Set(rows.map((r) => r.concurrency))].sort((a, b) => a - b);
  const engines = ["loopserve", "loopserve-noprefix", "hf"];
  host.insertAdjacentHTML("beforeend", legend(engines.map((e) => [e, COLOR[e], ENGINE_LABEL[e]])));
  responsive(host, (W) => {
  const wide = W >= 600;
  const H = wide ? 360 : 300, L = 48, R = wide ? 150 : 24, T = 22, Bm = 44;
  const Y = niceMax(Math.max(...rows.map((r) => r.output_tok_s.max)));
  const lx = (c: number) => Math.log2(c) / Math.log2(concs[concs.length - 1]);
  const sx = (c: number) => L + lx(c) * (W - L - R);
  const sy = (v: number) => T + (1 - v / Y) * (H - T - Bm);
  const ticks = Array.from({ length: 5 }, (_, i) => (Y / 4) * i);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Output tokens per second against clients on agent traces, for loopserve, the cache-off engine and HF static batching">`;
  s += `<g class="grid">${ticks.map((v) => `<line x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}"/>`).join("")}</g>`;
  s += ticks.map((v) => `<text x="${L - 8}" y="${sy(v) + 4}" text-anchor="end">${int(v)}</text>`).join("");
  s += concs.map((c) => `<text x="${sx(c)}" y="${H - Bm + 20}" text-anchor="middle">${c}</text>`).join("");
  s += `<text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">closed-loop clients</text>`;
  s += `<text x="4" y="${T - 10}">output tok/s</text>`;
  for (const e of engines) {
    const pts = concs.map((c) => rows.find((r) => r.engine === e && r.concurrency === c)!);
    const col = COLOR[e];
    s += `<polyline fill="none" stroke="${col}" stroke-width="2" ${e === "hf" ? 'stroke-dasharray="5 4"' : ""} points="${pts.map((p) => `${sx(p.concurrency)},${sy(p.output_tok_s.mean)}`).join(" ")}"/>`;
    for (const p of pts) {
      const x = sx(p.concurrency);
      s += `<g stroke="var(--text)" stroke-width="1.2"><line x1="${x}" x2="${x}" y1="${sy(p.output_tok_s.min)}" y2="${sy(p.output_tok_s.max)}"/><line x1="${x - 5}" x2="${x + 5}" y1="${sy(p.output_tok_s.min)}" y2="${sy(p.output_tok_s.min)}"/><line x1="${x - 5}" x2="${x + 5}" y1="${sy(p.output_tok_s.max)}" y2="${sy(p.output_tok_s.max)}"/></g>`;
      s += marker(e, x, sy(p.output_tok_s.mean), col);
    }
    const last = pts[pts.length - 1];
    if (wide) s += `<text class="lbl" x="${sx(last.concurrency) + 14}" y="${sy(last.output_tok_s.mean) + 4}">${ENGINE_LABEL[e]} ${t(last.output_tok_s.mean)}</text>`;
  }
  return s + `</svg>`;
  });
  const trows = rows.map((r) => [ENGINE_LABEL[r.engine], r.concurrency, `${t(r.output_tok_s.mean)} <small>(${t(r.output_tok_s.min)}–${t(r.output_tok_s.max)})</small>`, ms(r.ttft_p50_ms.mean), ms(r.ttft_p95_ms.mean), t(r.tpot_mean_ms.mean), `${int(r.computed_prompt_tokens.min)}${r.computed_prompt_tokens.max !== r.computed_prompt_tokens.min ? `–${int(r.computed_prompt_tokens.max)}` : ""} / ${int(r.prompt_tokens)}`]);
  tableToggle(host, table(["engine", "clients", "out tok/s (min–max)", "TTFT p50 ms", "TTFT p95 ms", "TPOT ms", "prompt tokens computed"], trows, "Session 2, agent traces, mean of three runs."), d.sources.agent, d.sha);
}

function kvSweep(host: HTMLElement, d: Summary) {
  const sizes = [...new Set(d.kv.map((r) => r.kv_gb))].sort((a, b) => a - b);
  const concs = [...new Set(d.kv.map((r) => r.concurrency))].sort((a, b) => a - b);
  const off = d.s2.find((r) => r.workload === "agent" && r.engine === "loopserve-noprefix" && r.concurrency === concs[concs.length - 1])!;
  host.insertAdjacentHTML("beforeend", legend([["loopserve", "var(--amber)", `${concs[concs.length - 1]} clients`], ["loopserve-noprefix", "var(--cyan)", `${concs[0]} clients`]]));
  responsive(host, (W) => {
  const wide = W >= 600;
  const H = wide ? 340 : 300, L = 48, R = wide ? 110 : 30, T = 22, Bm = 44;
  const Y = niceMax(Math.max(...d.kv.map((r) => r.output_tok_s)));
  const sx = (g: number) => L + (sizes.indexOf(g) / (sizes.length - 1)) * (W - L - R);
  const sy = (v: number) => T + (1 - v / Y) * (H - T - Bm);
  const ticks = Array.from({ length: 5 }, (_, i) => (Y / 4) * i);
  const style: Record<number, { col: string; shape: string }> = { [concs[0]]: { col: "var(--cyan)", shape: "loopserve-noprefix" }, [concs[concs.length - 1]]: { col: "var(--amber)", shape: "loopserve" } };
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Output tokens per second against KV pool size, at ${concs.join(" and ")} clients">`;
  s += `<g class="grid">${ticks.map((v) => `<line x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}"/>`).join("")}</g>`;
  s += ticks.map((v) => `<text x="${L - 8}" y="${sy(v) + 4}" text-anchor="end">${int(v)}</text>`).join("");
  s += sizes.map((g) => `<text x="${sx(g)}" y="${H - Bm + 20}" text-anchor="middle">${g} GiB</text>`).join("");
  s += `<text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">KV pool size (prefix cache on)</text>`;
  s += `<text x="4" y="${T - 10}">output tok/s</text>`;
  s += `<line x1="${L}" x2="${W - R}" y1="${sy(off.output_tok_s.mean)}" y2="${sy(off.output_tok_s.mean)}" stroke="var(--rose)" stroke-width="1.5" stroke-dasharray="6 5"/>`;
  s += `<text class="lbl" fill="var(--rose)" x="${L + 8}" y="${sy(off.output_tok_s.mean) - 8}">cache off, ${off.kv_gb} GiB pool, ${off.concurrency} clients: ${t(off.output_tok_s.mean)}</text>`;
  for (const c of concs) {
    const pts = sizes.map((g) => d.kv.find((r) => r.kv_gb === g && r.concurrency === c)!);
    const st = style[c];
    s += `<polyline fill="none" stroke="${st.col}" stroke-width="2" points="${pts.map((p) => `${sx(p.kv_gb)},${sy(p.output_tok_s)}`).join(" ")}"/>`;
    for (const p of pts) s += marker(st.shape, sx(p.kv_gb), sy(p.output_tok_s), st.col);
    const last = pts[pts.length - 1];
    if (wide) s += `<text class="lbl" x="${sx(last.kv_gb) + 12}" y="${sy(last.output_tok_s) + 4}">${c} clients ${t(last.output_tok_s)}</text>`;
  }
  return s + `</svg>`;
  });
  const trows = [...d.kv].sort((a, b) => a.kv_gb - b.kv_gb || a.concurrency - b.concurrency).map((r) => [`${r.kv_gb} GiB`, int(r.blocks), r.concurrency, t(r.output_tok_s), `${ms(r.ttft_p50_ms)} / ${ms(r.ttft_p95_ms)}`, `${t(r.cached_share * 100)}%`, int(r.preemptions), int(r.evicted_blocks)]);
  tableToggle(host, table(["KV pool", "blocks", "clients", "out tok/s", "TTFT p50 / p95 ms", "from cache", "preemptions", "blocks evicted"], trows, "One run per row."), d.sources.kv, d.sha);
}

const wl = (w: string) => (w === "agent" ? "agent" : "ShareGPT-style");

function vllm(host: HTMLElement, d: Summary) {
  const rows = d.vllm;
  host.insertAdjacentHTML("beforeend", `<div class="legend"><span><i class="sw sw-h" aria-hidden="true"></i>vLLM, one run</span><span><i class="sw sw-a" aria-hidden="true"></i>loopserve, mean of three</span></div>`);
  responsive(host, (W) => {
  const wide = W >= 600;
  const L = wide ? 150 : 8, R = wide ? 40 : 8, T = 10, rowH = wide ? 58 : 84, off = wide ? 0 : 22;
  const H = T + rows.length * rowH + 30;
  const X = niceMax(Math.max(...rows.map((r) => Math.max(r.vllm_tok_s, r.loopserve_max))));
  const sx = (v: number) => L + (v / X) * (W - L - R);
  const ticks = Array.from({ length: 5 }, (_, i) => (X / 4) * i);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="vLLM against loopserve output tokens per second in five settings">`;
  s += `<defs><pattern id="vh" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#2a3140"/><line x1="0" y1="0" x2="0" y2="6" stroke="#8a93a6" stroke-width="2"/></pattern></defs>`;
  s += `<g class="grid">${ticks.map((v) => `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T}" y2="${H - 26}"/>`).join("")}</g>`;
  s += ticks.map((v) => `<text x="${sx(v)}" y="${H - 8}" text-anchor="middle">${int(v)}</text>`).join("");
  rows.forEach((r, i) => {
    const y = T + i * rowH + 6 + off;
    const name = `${wl(r.workload)}, ${r.concurrency} client${r.concurrency > 1 ? "s" : ""}`;
    s += wide
      ? `<text class="lbl" x="${L - 12}" y="${y + 13}" text-anchor="end">${wl(r.workload)}</text><text x="${L - 12}" y="${y + 29}" text-anchor="end">${r.concurrency} client${r.concurrency > 1 ? "s" : ""}</text>`
      : `<text class="lbl" x="${L}" y="${y - 8}">${name}</text>`;
    s += `<rect x="${L}" y="${y}" width="${sx(r.vllm_tok_s) - L}" height="18" fill="url(#vh)"/>`;
    s += `<rect x="${L}" y="${y + 21}" width="${sx(r.loopserve_tok_s) - L}" height="18" fill="var(--amber)"/>`;
    const lab = (x: number, yy: number, txt: string, cls: string) => {
      const inside = x > W - 150;
      const ink = cls ? 'fill="var(--bg)"' : 'fill="var(--text)" stroke="var(--bg)" stroke-width="4" paint-order="stroke"';
      return `<text class="${cls}" x="${inside ? x - 6 : x + 6}" y="${yy}" ${inside ? `text-anchor="end" ${ink}` : ""}>${txt}</text>`;
    };
    s += lab(sx(r.vllm_tok_s), y + 13, `${t(r.vllm_tok_s)}`, "");
    s += lab(sx(r.loopserve_tok_s), y + 34, `${t(r.loopserve_tok_s)} · vLLM ${t(r.ratio, 2)}x`, "lbl");
  });
  return s + `</svg>`;
  });
  const trows = rows.map((r) => [wl(r.workload), r.concurrency, t(r.vllm_tok_s), `${t(r.loopserve_tok_s)} <small>(${t(r.loopserve_min)}–${t(r.loopserve_max)})</small>`, `${t(r.ratio, 2)}x`, t(r.vllm_tpot_ms)]);
  tableToggle(host, table(["workload", "clients", "vLLM tok/s", "loopserve tok/s (session 2)", "vLLM / loopserve", "vLLM TPOT ms"], trows, "vLLM: one run per row, third session."), d.sources.vllmAgent, d.sha);
}

function gather(host: HTMLElement, d: Summary) {
  const rows = d.gather.map((r) => [`batch ${r.batch}`, `${r.ctx.toLocaleString("en-US")}`, t(r.paged_us), t(r.contiguous_us), t(r.gather_us), `${t(r.ratio, 2)}x`]);
  host.appendChild(Object.assign(document.createElement("div"), { className: "table-wrap" })).appendChild(
    table(["batch", "context", "paged µs", "contiguous µs", "gather alone µs", "paged / contiguous"], rows, `One layer's decode attention on the T4. Source: <a href="${d.sources.gather.url}">${d.sources.gather.path}</a>`),
  );
}

export async function mount(host: HTMLElement, kind: string) {
  const d = await getJSON<Summary>("summary.json");
  host.innerHTML = "";
  if (kind === "chart-throughput") throughput(host, d);
  else if (kind === "chart-kv") kvSweep(host, d);
  else if (kind === "chart-vllm") vllm(host, d);
  else if (kind === "table-gather") gather(host, d);
}
