import { getJSON, el, id, int, ms, t, table, tableToggle, ENGINE_LABEL, type Summary } from "./data";

interface Bar { key: string; label: string; mean: number; min: number; max: number; runs: number; note: string; cls: string }

export async function mount(host: HTMLElement) {
  const d = await getJSON<Summary>("summary.json");
  host.innerHTML = "";

  const workloads = [
    { key: "agent", label: "Agent traces" },
    { key: "sharegpt", label: "ShareGPT-style (nothing shared)" },
  ];
  const concsFor = (w: string) => [...new Set(d.s2.filter((r) => r.workload === w).map((r) => r.concurrency))].sort((a, b) => a - b);
  const kvSizes = [...new Set(d.kv.map((r) => r.kv_gb))].sort((a, b) => b - a);
  const mainKv = d.s2[0].kv_gb;

  const controls = el("div", { class: "controls" });
  const wId = id("wl");
  const wLabel = el("label", { class: "ctl", for: wId }, "Workload");
  const wSel = el("select", { id: wId });
  wSel.innerHTML = workloads.map((w) => `<option value="${w.key}">${w.label}</option>`).join("");
  wLabel.appendChild(wSel);

  const cSet = el("fieldset", { class: "seg" });
  cSet.innerHTML = `<legend>Clients</legend><div class="seg-row"></div>`;
  const cRow = cSet.querySelector(".seg-row") as HTMLElement;

  const kId = id("kv");
  const kLabel = el("label", { class: "ctl", for: kId }, "KV pool");
  const kSel = el("select", { id: kId });
  kLabel.appendChild(kSel);
  controls.append(wLabel, cSet, kLabel);

  const chart = el("div", { class: "chart" });
  const stats = el("dl", { class: "stats" });
  const live = el("p", { class: "sr-only", "aria-live": "polite" });
  const note = el("p", { class: "note" });
  host.append(controls, chart, stats, note, live);

  const tableHost = el("div");
  host.appendChild(tableHost);

  let workload = "agent";
  let clients = 32;
  let kv = `main`;

  function renderClients() {
    const cs = concsFor(workload);
    if (!cs.includes(clients)) clients = cs[cs.length - 1];
    cRow.innerHTML = cs.map((c) => `<button type="button" class="btn" data-c="${c}" aria-pressed="${c === clients}">${c}</button>`).join("");
  }
  function renderKv() {
    const opts = [`<option value="main">${mainKv} GiB (3 runs)</option>`];
    const sweep = workload === "agent" && d.kv.some((r) => r.concurrency === clients);
    if (sweep) for (const g of kvSizes) opts.push(`<option value="${g}">${g} GiB (pool sweep, 1 run)</option>`);
    kSel.innerHTML = opts.join("");
    kSel.disabled = !sweep;
    if (!sweep) kv = "main";
    kSel.value = kv;
    if (kSel.value !== kv) { kv = "main"; kSel.value = "main"; }
  }

  // The axis stays fixed per workload, so changing clients or pool moves only the bars.
  function axisMax(w: string) {
    let m = 0;
    for (const r of d.s2) if (r.workload === w) m = Math.max(m, r.output_tok_s.max);
    for (const r of d.vllm) if (r.workload === w) m = Math.max(m, r.vllm_tok_s);
    if (w === "agent") for (const r of d.kv) m = Math.max(m, r.output_tok_s);
    const step = m > 1000 ? 250 : 100;
    return Math.ceil(m / step) * step;
  }

  function render() {
    const rows = d.s2.filter((r) => r.workload === workload && r.concurrency === clients);
    const kvRow = kv === "main" ? null : d.kv.find((r) => r.kv_gb === Number(kv) && r.concurrency === clients) ?? null;
    const vl = d.vllm.find((r) => r.workload === workload && r.concurrency === clients);
    const bars: Bar[] = [];
    for (const r of rows) {
      if (r.engine === "loopserve" && kvRow) {
        bars.push({ key: r.engine, label: `loopserve, ${kvRow.kv_gb} GiB pool`, mean: kvRow.output_tok_s, min: kvRow.output_tok_s, max: kvRow.output_tok_s, runs: 1, note: "1 run", cls: "ls" });
      } else {
        bars.push({ key: r.engine, label: ENGINE_LABEL[r.engine] + (kvRow ? `, ${mainKv} GiB` : ""), mean: r.output_tok_s.mean, min: r.output_tok_s.min, max: r.output_tok_s.max, runs: r.repeats, note: `${r.repeats} runs`, cls: r.engine === "loopserve" ? "ls" : r.engine === "hf" ? "hf" : "off" });
      }
    }
    if (vl) bars.push({ key: "vllm", label: "vLLM, other session", mean: vl.vllm_tok_s, min: vl.vllm_tok_s, max: vl.vllm_tok_s, runs: 1, note: "1 run", cls: "vl" });

    const W = Math.round(Math.min(860, Math.max(300, chart.clientWidth || 760)));
    const wide = W >= 600;
    const rowH = wide ? 46 : 62, left = wide ? 190 : 8, right = wide ? 90 : 70, top = wide ? 10 : 26;
    const H = top + bars.length * rowH + 30;
    const X = axisMax(workload);
    const sx = (v: number) => left + (v / X) * (W - left - right);
    const ticks = Array.from({ length: 5 }, (_, i) => (X / 4) * i);
    const fill: Record<string, string> = { ls: "var(--amber)", off: "var(--rose)", hf: "var(--grey)", vl: "url(#hatch)" };
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Output tokens per second by engine">`;
    svg += `<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#2a3140"/><line x1="0" y1="0" x2="0" y2="6" stroke="#8a93a6" stroke-width="2"/></pattern></defs>`;
    svg += `<g class="grid">${ticks.map((v) => `<line x1="${sx(v)}" x2="${sx(v)}" y1="${top - 4}" y2="${H - 26}"/>`).join("")}</g>`;
    svg += ticks.map((v) => `<text x="${sx(v)}" y="${H - 8}" text-anchor="middle">${int(v)}</text>`).join("");
    bars.forEach((b, i) => {
      const y = top + i * rowH + 8;
      const h = 22;
      svg += wide ? `<text class="lbl" x="${left - 12}" y="${y + 15}" text-anchor="end">${b.label}</text>` : `<text class="lbl" x="${left}" y="${y - 7}">${b.label} <tspan fill="var(--muted)">(${b.note})</tspan></text>`;
      svg += `<rect x="${left}" y="${y}" width="${Math.max(1, sx(b.mean) - left)}" height="${h}" fill="${fill[b.cls]}" rx="1"/>`;
      if (b.max > b.min) {
        svg += `<g stroke="var(--text)" stroke-width="1.5"><line x1="${sx(b.min)}" x2="${sx(b.max)}" y1="${y + h / 2}" y2="${y + h / 2}"/><line x1="${sx(b.min)}" x2="${sx(b.min)}" y1="${y + 5}" y2="${y + h - 5}"/><line x1="${sx(b.max)}" x2="${sx(b.max)}" y1="${y + 5}" y2="${y + h - 5}"/></g>`;
      }
      svg += `<text class="lbl" x="${sx(b.max) + 8}" y="${y + 15}">${t(b.mean)}</text>`;
    });
    svg += `<text x="${W - 4}" y="${H - 8}" text-anchor="end">tok/s</text></svg>`;
    chart.innerHTML = svg;

    const ls = rows.find((r) => r.engine === "loopserve")!;
    const p50 = kvRow ? kvRow.ttft_p50_ms : ls.ttft_p50_ms.mean;
    const p95 = kvRow ? kvRow.ttft_p95_ms : ls.ttft_p95_ms.mean;
    const span = (a: number, b: number) => (t(a) === t(b) ? `${t(a)}%` : `${t(a)}–${t(b)}%`);
    const hit = kvRow ? `${t(kvRow.cached_share * 100)}%` : span(ls.cached_share.min * 100, ls.cached_share.max * 100);
    const ev = kvRow ? kvRow.evicted_blocks : ls.evicted_blocks ?? 0;
    const pre = kvRow ? kvRow.preemptions : ls.preemptions ?? 0;
    stats.innerHTML =
      `<div><dt>loopserve TTFT p50</dt><dd>${ms(p50)} ms</dd></div>` +
      `<div><dt>loopserve TTFT p95</dt><dd>${ms(p95)} ms</dd></div>` +
      `<div><dt>Prompt tokens from cache</dt><dd style="color:var(--amber)">${hit}</dd></div>` +
      `<div><dt>Blocks evicted</dt><dd>${int(ev)}</dd></div>` +
      `<div><dt>Preemptions</dt><dd>${int(pre)}</dd></div>`;
    note.textContent = kvRow
      ? `With a ${kvRow.kv_gb} GiB pool (${int(kvRow.blocks)} blocks) the mean decode batch was ${t(kvRow.mean_decode_batch)}. The other engines ran with the ${mainKv} GiB pool. vLLM ran once, in a third session.`
      : `Means of ${ls.repeats} interleaved runs in session 2; whiskers are the min and max. vLLM ran once, in a third session, so compare it loosely.`;
    const off = rows.find((r) => r.engine === "loopserve-noprefix");
    live.textContent = `${workloads.find((w) => w.key === workload)!.label}, ${clients} clients: loopserve ${t(bars[0].mean)} output tokens per second` +
      (off ? `, cache off ${t(off.output_tok_s.mean)}` : "") + (vl ? `, vLLM ${t(vl.vllm_tok_s)}` : "") + `. TTFT p50 ${ms(p50)} ms, p95 ${ms(p95)} ms; ${int(ev)} blocks evicted.`;

    const trows: (string | number)[][] = rows.map((r) => {
      const useKv = r.engine === "loopserve" && kvRow;
      return useKv
        ? [`loopserve (${kvRow!.kv_gb} GiB)`, t(kvRow!.output_tok_s), "1 run", ms(kvRow!.ttft_p50_ms), ms(kvRow!.ttft_p95_ms), `${t(kvRow!.cached_share * 100)}%`, int(kvRow!.evicted_blocks)]
        : [ENGINE_LABEL[r.engine], `${t(r.output_tok_s.mean)} <small>(${t(r.output_tok_s.min)}–${t(r.output_tok_s.max)})</small>`, `${r.repeats} runs`, ms(r.ttft_p50_ms.mean), ms(r.ttft_p95_ms.mean), span(r.cached_share.min * 100, r.cached_share.max * 100), r.evicted_blocks === null ? "–" : int(r.evicted_blocks)];
    });
    if (vl) trows.push(["vLLM (other session)", t(vl.vllm_tok_s), "1 run", ms(vl.vllm_ttft_p50_ms), ms(vl.vllm_ttft_p95_ms), "–", "–"]);
    tableHost.innerHTML = "";
    const src = kvRow ? d.sources.kv : workload === "agent" ? d.sources.agent : d.sources.sharegpt;
    tableToggle(tableHost, table(["engine", "out tok/s", "runs", "TTFT p50 ms", "TTFT p95 ms", "from cache", "evicted"], trows), src, d.sha);
  }

  let lastW = 0;
  if ("ResizeObserver" in window) new ResizeObserver(() => { const w = chart.clientWidth; if (Math.abs(w - lastW) > 24) { lastW = w; render(); } }).observe(chart);
  wSel.addEventListener("change", () => { workload = wSel.value; renderClients(); renderKv(); render(); });
  cRow.addEventListener("click", (e) => {
    const b = (e.target as HTMLElement).closest("button");
    if (!b) return;
    clients = Number(b.dataset.c);
    cRow.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    renderKv();
    render();
  });
  kSel.addEventListener("change", () => { kv = kSel.value; render(); });
  renderClients();
  renderKv();
  render();
}
