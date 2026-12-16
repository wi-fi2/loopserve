export interface Range { mean: number; min: number; max: number; runs: number[] }
export interface S2Row {
  workload: string; engine: string; concurrency: number; repeats: number;
  output_tok_s: Range; req_s: Range; ttft_p50_ms: Range; ttft_p95_ms: Range; tpot_mean_ms: Range;
  prompt_tokens: number; computed_prompt_tokens: { min: number; max: number }; cached_share: { min: number; max: number };
  evicted_blocks: number | null; preemptions: number | null; kv_gb: number;
}
export interface KvRow {
  kv_gb: number; blocks: number; concurrency: number; output_tok_s: number; req_s: number; ttft_p50_ms: number;
  ttft_p95_ms: number; tpot_mean_ms: number; cached_share: number; preemptions: number; evicted_blocks: number; mean_decode_batch: number;
}
export interface VllmRow { workload: string; concurrency: number; vllm_tok_s: number; loopserve_tok_s: number; loopserve_min: number; loopserve_max: number; ratio: number; vllm_tpot_ms: number; vllm_ttft_p50_ms: number; vllm_ttft_p95_ms: number }
export interface GatherRow { batch: number; ctx: number; ratio: number; paged_us: number; contiguous_us: number; gather_us: number }
export interface Source { path: string; url: string }
export interface Summary {
  sha: string; short: string; sources: Record<string, Source>; fmt: Record<string, string | number>;
  s2: S2Row[]; kv: KvRow[]; vllm: VllmRow[]; gather: GatherRow[];
}
export interface Step { step: number; prompt: number; output: number; cached: number; computed: number; ttft_ms: number; ttft_off_ms: number; tool: number | null }
export interface Stepper { block_size: number; system_len: number; steps: Step[]; source: Source }

const base = import.meta.env.BASE_URL;
const cache = new Map<string, Promise<unknown>>();
export function getJSON<T>(name: string): Promise<T> {
  if (!cache.has(name)) {
    cache.set(name, fetch(`${base}data/${name}`).then((r) => {
      if (!r.ok) throw new Error(`could not load ${name}`);
      return r.json();
    }));
  }
  return cache.get(name) as Promise<T>;
}

// Truncate, never round up, as the repo's README does.
export function t(x: number, d = 1): string {
  const f = 10 ** d;
  const v = Math.floor(x * f + 1e-9) / f;
  return v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
}
export const int = (x: number) => Math.round(x).toLocaleString("en-US");
export const ms = (x: number) => Math.floor(x + 1e-9).toLocaleString("en-US");

export const ENGINE_LABEL: Record<string, string> = {
  loopserve: "loopserve",
  "loopserve-noprefix": "cache off",
  hf: "HF static",
  vllm: "vLLM (reference)",
};

export function el<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, html = ""): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (html) e.innerHTML = html;
  return e;
}

let uid = 0;
export const id = (p: string) => `${p}-${++uid}`;

// A chart's footer: a button that shows the same numbers as a table, and the source link.
export function tableToggle(host: HTMLElement, table: HTMLTableElement, source: Source, sha: string) {
  const wrap = el("div", { class: "table-wrap", id: id("tbl") });
  wrap.hidden = true;
  wrap.appendChild(table);
  const foot = el("div", { class: "chart-foot" });
  const btn = el("button", { class: "btn", type: "button", "aria-expanded": "false", "aria-controls": wrap.id }, "Show as table");
  btn.addEventListener("click", () => {
    const open = wrap.hidden;
    wrap.hidden = !open;
    btn.setAttribute("aria-expanded", String(open));
    btn.textContent = open ? "Hide table" : "Show as table";
  });
  const src = el("span", {}, `Source: <a href="${source.url}">${source.path}</a> @ ${sha.slice(0, 7)}`);
  foot.append(btn, src);
  host.append(foot, wrap);
}

export function table(head: string[], rows: (string | number)[][], caption = ""): HTMLTableElement {
  const tb = el("table", { class: "data" });
  tb.innerHTML =
    (caption ? `<caption>${caption}</caption>` : "") +
    `<thead><tr>${head.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead>` +
    `<tbody>${rows.map((r) => `<tr>${r.map((c, i) => (i === 0 ? `<th scope="row">${c}</th>` : `<td>${c}</td>`)).join("")}</tr>`).join("")}</tbody>`;
  return tb;
}
