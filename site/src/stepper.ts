import { getJSON, el, id, int, ms, t, table, tableToggle, type Stepper, type Summary } from "./data";

export async function mount(host: HTMLElement) {
  const [data, summary] = await Promise.all([getJSON<Stepper>("stepper.json"), getJSON<Summary>("summary.json")]);
  const steps = data.steps;
  const B = data.block_size;
  host.innerHTML = "";

  const sliderId = id("step");
  const controls = el("div", { class: "controls" });
  const prev = el("button", { class: "btn", type: "button" }, "Previous step");
  const next = el("button", { class: "btn", type: "button" }, "Next step");
  const label = el("label", { class: "ctl", for: sliderId }, `Step <span class="readout" aria-hidden="true"></span>`);
  const slider = el("input", { type: "range", id: sliderId, min: "1", max: String(steps.length), step: "1", value: "1" });
  label.appendChild(slider);
  controls.append(prev, next, label);

  const grid = el("div", { class: "blocks", role: "img" });
  const legend = el("div", { class: "legend" },
    `<span><i class="blk c" aria-hidden="true"></i> reused from the prefix cache</span>` +
    `<span><i class="blk n" aria-hidden="true"></i> computed for this step</span>` +
    `<span>one square = ${B} tokens</span>`);
  const stats = el("dl", { class: "stats" });
  const live = el("p", { class: "sr-only", "aria-live": "polite" });
  const note = el("p", { class: "note" },
    `The first trajectory of session 2, run 1, at one client. Time to first token is that request's own; "without cache" is the same request in the cache-off run.`);

  host.append(controls, grid, legend, stats, live, note);

  const rows = steps.map((s) => [
    String(s.step), int(s.prompt), int(s.cached), int(s.computed), `${t((s.cached / s.prompt) * 100)}%`, ms(s.ttft_ms), ms(s.ttft_off_ms),
  ]);
  tableToggle(host, table(["step", "prompt tokens", "from cache", "computed", "share cached", "TTFT ms, cache on", "TTFT ms, cache off"], rows), data.source, summary.sha);

  let shown = 0;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function render(n: number) {
    const s = steps[n - 1];
    const blocks = Math.ceil(s.prompt / B);
    const cachedBlocks = s.cached / B;
    const prevBlocks = shown ? Math.ceil(steps[shown - 1].prompt / B) : 0;
    const forward = n === shown + 1;
    const frag = document.createDocumentFragment();
    let k = 0;
    for (let b = 0; b < blocks; b++) {
      const i = document.createElement("i");
      i.className = `blk ${b < cachedBlocks ? "c" : "n"}`;
      const isLastPartial = b === blocks - 1 && s.prompt % B !== 0;
      if (isLastPartial) {
        i.classList.add("part");
        i.style.setProperty("--cut", `${(1 - (s.prompt % B) / B) * 100}%`);
      }
      // Stepping forward, the blocks this step adds slide into their slots.
      if (!reduce && forward && b >= Math.min(prevBlocks, cachedBlocks)) {
        i.classList.add("enter");
        i.style.setProperty("--d", `${Math.min(k++ * 14, 360)}ms`);
      }
      frag.appendChild(i);
    }
    grid.replaceChildren(frag);
    const share = t((s.cached / s.prompt) * 100);
    grid.setAttribute("aria-label", `Step ${s.step}: ${blocks} blocks, ${cachedBlocks} reused, ${blocks - cachedBlocks} computed`);
    stats.innerHTML =
      `<div><dt>Prompt tokens</dt><dd>${int(s.prompt)}</dd></div>` +
      `<div><dt>Reused from cache</dt><dd style="color:var(--amber)">${int(s.cached)} <small>${share}%</small></dd></div>` +
      `<div><dt>Computed this step</dt><dd style="color:var(--rose)">${int(s.computed)}</dd></div>` +
      `<div><dt>Time to first token</dt><dd>${ms(s.ttft_ms)} ms <small>vs ${ms(s.ttft_off_ms)} ms without cache</small></dd></div>`;
    (label.querySelector(".readout") as HTMLElement).textContent = `${s.step} of ${steps.length}`;
    live.textContent = `Step ${s.step} of ${steps.length}: ${int(s.prompt)} prompt tokens, ${int(s.cached)} reused from cache, ${int(s.computed)} computed. First token after ${ms(s.ttft_ms)} ms, against ${ms(s.ttft_off_ms)} ms without the cache.`;
    slider.value = String(n);
    prev.disabled = n === 1;
    next.disabled = n === steps.length;
    shown = n;
  }

  prev.addEventListener("click", () => render(Math.max(1, shown - 1)));
  next.addEventListener("click", () => render(Math.min(steps.length, shown + 1)));
  slider.addEventListener("input", () => render(Number(slider.value)));
  render(1);
}
