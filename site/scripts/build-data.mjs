// Reads the committed benchmark results under results/ and writes the trimmed JSON the page renders.
// Every number on the page comes from the files written here. The build fails if a source is missing.
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { execSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, "..", "..");
const out = join(here, "..", "public", "data");
mkdirSync(out, { recursive: true });

const REPO_URL = "https://github.com/wi-fi2/loopserve";

function load(rel) {
  const p = join(repo, rel);
  if (!existsSync(p)) {
    console.error(`build-data: missing source file ${rel}`);
    process.exit(1);
  }
  return JSON.parse(readFileSync(p, "utf8"));
}

let sha = process.env.GITHUB_SHA;
if (!sha) {
  try {
    sha = execSync("git rev-parse HEAD", { cwd: repo }).toString().trim();
  } catch {
    console.error("build-data: cannot determine the commit SHA");
    process.exit(1);
  }
}
const short = sha.slice(0, 7);
const src = (rel) => `${REPO_URL}/blob/${sha}/${rel}`;

// The repo's README truncates numbers to the precision shown, never rounding up. The page does the same.
function trunc(x, d) {
  const f = 10 ** d;
  const v = Math.floor(x * f + 1e-9) / f;
  return v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
}
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const min = (a) => Math.min(...a);
const max = (a) => Math.max(...a);

const F = {
  agent: "results/t4-repeats/agent.json",
  sharegpt: "results/t4-repeats/sharegpt.json",
  kv: "results/t4-repeats/kv.json",
  vllmAgent: "results/t4-repeats/vllm-agent.json",
  vllmShare: "results/t4-repeats/vllm-sharegpt.json",
  s1Agent: "results/t4/agent.json",
  s1Share: "results/t4/sharegpt.json",
  gather: "results/t4/gather.json",
  parity16: "results/t4/parity-cuda-float16.txt",
  parity32: "results/t4/parity-cuda-float32.txt",
};
for (const rel of [F.parity16, F.parity32]) {
  if (!existsSync(join(repo, rel))) {
    console.error(`build-data: missing source file ${rel}`);
    process.exit(1);
  }
}

const agent = load(F.agent);
const share = load(F.sharegpt);
const kv = load(F.kv);
const vllmAgent = load(F.vllmAgent);
const vllmShare = load(F.vllmShare);
const s1Agent = load(F.s1Agent);
const s1Share = load(F.s1Share);
const gather = load(F.gather);

const ENGINES = ["loopserve", "loopserve-noprefix", "hf"];
const METRICS = ["output_tok_s", "req_s", "ttft_p50_ms", "ttft_p95_ms", "tpot_mean_ms"];

// Session 2: three interleaved runs per configuration; mean with min and max.
function aggregate(file, workload) {
  const rows = [];
  const concs = [...new Set(file.runs.map((r) => r.concurrency))].sort((a, b) => a - b);
  for (const engine of ENGINES) {
    for (const c of concs) {
      const runs = file.runs.filter((r) => r.engine === engine && r.concurrency === c);
      if (!runs.length) continue;
      const row = { workload, engine, concurrency: c, repeats: runs.length };
      for (const m of METRICS) {
        const v = runs.map((r) => r[m]);
        row[m] = { mean: mean(v), min: min(v), max: max(v), runs: v };
      }
      row.prompt_tokens = runs[0].prompt_tokens;
      row.computed_prompt_tokens = { min: min(runs.map((r) => r.computed_prompt_tokens ?? r.prompt_tokens)), max: max(runs.map((r) => r.computed_prompt_tokens ?? r.prompt_tokens)) };
      row.cached_share = { min: min(runs.map((r) => (r.cached_prompt_tokens ?? 0) / r.prompt_tokens)), max: max(runs.map((r) => (r.cached_prompt_tokens ?? 0) / r.prompt_tokens)) };
      row.prefill_time_s = runs[0].prefill_time_s !== undefined ? { min: min(runs.map((r) => r.prefill_time_s)), max: max(runs.map((r) => r.prefill_time_s)) } : null;
      row.evicted_blocks = runs[0].evicted_blocks !== undefined ? max(runs.map((r) => r.evicted_blocks)) : null;
      row.preemptions = runs[0].preemptions !== undefined ? max(runs.map((r) => r.preemptions)) : null;
      row.kv_gb = file.meta.kv_gb;
      rows.push(row);
    }
  }
  return rows;
}
const s2 = [...aggregate(agent, "agent"), ...aggregate(share, "sharegpt")];
const find = (w, e, c) => s2.find((r) => r.workload === w && r.engine === e && r.concurrency === c);

function ratio(a, b) {
  return {
    mean: a.output_tok_s.mean / b.output_tok_s.mean,
    min: a.output_tok_s.min / b.output_tok_s.max,
    max: a.output_tok_s.max / b.output_tok_s.min,
  };
}
const ablation = [1, 8, 32].map((c) => {
  const on = find("agent", "loopserve", c);
  const off = find("agent", "loopserve-noprefix", c);
  const r = ratio(on, off);
  return { concurrency: c, ratio: r, ratio_fmt: `${trunc(r.mean, 2)}x`, range_fmt: `${trunc(r.min, 2)}-${trunc(r.max, 2)}x` };
});

// Cache hit share over every loopserve agent run in session 2.
const lsAgentRuns = agent.runs.filter((r) => r.engine === "loopserve");
const hitShares = lsAgentRuns.map((r) => r.cached_prompt_tokens / r.prompt_tokens);
const lsAgentOn = agent.runs.filter((r) => r.engine === "loopserve");
const lsAgentOff = agent.runs.filter((r) => r.engine === "loopserve-noprefix");

// vLLM reference (third session, one run each) against session 2's loopserve means.
const vllm = [];
for (const [w, file] of [["agent", vllmAgent], ["sharegpt", vllmShare]]) {
  for (const r of file.runs) {
    const ls = find(w, "loopserve", r.concurrency);
    if (!ls) continue;
    vllm.push({ workload: w, concurrency: r.concurrency, vllm_tok_s: r.output_tok_s, loopserve_tok_s: ls.output_tok_s.mean, loopserve_min: ls.output_tok_s.min, loopserve_max: ls.output_tok_s.max, ratio: r.output_tok_s / ls.output_tok_s.mean, vllm_tpot_ms: r.tpot_mean_ms, vllm_ttft_p50_ms: r.ttft_p50_ms, vllm_ttft_p95_ms: r.ttft_p95_ms });
  }
}
const vllmWins = vllm.filter((v) => v.ratio > 1);

// KV pool sweep (session 2, one run each).
const kvRows = kv.runs.map((r) => ({
  kv_gb: r.kv_gb, blocks: r.kv_pool_blocks, concurrency: r.concurrency, output_tok_s: r.output_tok_s, req_s: r.req_s,
  ttft_p50_ms: r.ttft_p50_ms, ttft_p95_ms: r.ttft_p95_ms, tpot_mean_ms: r.tpot_mean_ms, cached_share: r.cached_prompt_tokens / r.prompt_tokens,
  preemptions: r.preemptions, evicted_blocks: r.evicted_blocks, mean_decode_batch: r.mean_decode_batch,
}));

// Session 1 sweep, one run per point.
const s1 = [];
for (const [w, file] of [["agent", s1Agent], ["sharegpt", s1Share]]) {
  for (const r of file.runs) s1.push({ workload: w, engine: r.engine, concurrency: r.concurrency, output_tok_s: r.output_tok_s, ttft_p50_ms: r.ttft_p50_ms, ttft_p95_ms: r.ttft_p95_ms });
}
// Between sessions: same configuration, session 2 mean against session 1's single run.
const between = [];
for (const r of s2) {
  const one = s1.find((x) => x.workload === r.workload && x.engine === r.engine && x.concurrency === r.concurrency);
  if (one) between.push((r.output_tok_s.mean - one.output_tok_s) / one.output_tok_s);
}

// Paged gather against a contiguous cache (T4).
const gatherRows = gather.rows.map((r) => ({ batch: r.batch, ctx: r.ctx, ratio: r.paged_over_contiguous, paged_us: r.paged_us, contiguous_us: r.contiguous_us, gather_us: r.gather_us }));
const gatherT4 = gatherRows.filter((r) => r.ctx >= 1024);

// Stepper: the first trajectory, as run at one client in session 2 (run 1). With one client, requests
// run one after another, so the first `steps` requests are the first trajectory's steps.
const steps = agent.meta.spec.steps;
const block = agent.meta.block_size;
const onRun = agent.runs.find((r) => r.engine === "loopserve" && r.concurrency === 1 && r.repeat === 0);
const offRun = agent.runs.find((r) => r.engine === "loopserve-noprefix" && r.concurrency === 1 && r.repeat === 0);
const traj = onRun.per_request.slice(0, steps).map((q, i) => ({
  step: i + 1, prompt: q[3], output: q[4], cached: q[5], computed: q[3] - q[5],
  ttft_ms: q[1] * 1000, ttft_off_ms: offRun.per_request[i][1] * 1000,
}));
// Check the reading of per_request: each step re-sends the last prompt and output, and the cache
// returns all of it that fills whole blocks.
for (let i = 0; i + 1 < traj.length; i++) {
  const expect = Math.floor((traj[i].prompt + traj[i].output) / block) * block;
  if (traj[i + 1].cached !== expect) {
    console.error(`build-data: step ${i + 2} cached ${traj[i + 1].cached}, expected ${expect}`);
    process.exit(1);
  }
  if (offRun.per_request[i][3] !== traj[i].prompt) {
    console.error("build-data: cache-off run has a different request order");
    process.exit(1);
  }
}
traj.forEach((t, i) => {
  t.tool = i + 1 < traj.length ? traj[i + 1].prompt - t.prompt - t.output : null;
});

const spec = agent.meta.spec;
const pct = (x) => trunc(x * 100, 1);
const fmt = {
  sha: short,
  hit_min: pct(min(hitShares)), hit_max: pct(max(hitShares)),
  ablation32: ablation[2].ratio_fmt, ablation32_range: ablation[2].range_fmt,
  ablation8: ablation[1].ratio_fmt, ablation1: ablation[0].ratio_fmt,
  tok32: trunc(find("agent", "loopserve", 32).output_tok_s.mean, 1),
  tok32_off: trunc(find("agent", "loopserve-noprefix", 32).output_tok_s.mean, 1),
  computed_min: min(lsAgentOn.map((r) => r.computed_prompt_tokens)).toLocaleString("en-US"),
  computed_max: max(lsAgentOn.map((r) => r.computed_prompt_tokens)).toLocaleString("en-US"),
  prompt_tokens: agent.runs[0].prompt_tokens.toLocaleString("en-US"),
  prefill_off_min: trunc(min(lsAgentOff.map((r) => r.prefill_time_s)), 1), prefill_off_max: trunc(max(lsAgentOff.map((r) => r.prefill_time_s)), 1),
  prefill_on_min: trunc(min(lsAgentOn.map((r) => r.prefill_time_s)), 1), prefill_on_max: trunc(max(lsAgentOn.map((r) => r.prefill_time_s)), 1),
  tpot_off_1: trunc(find("agent", "loopserve-noprefix", 1).tpot_mean_ms.mean, 1), tpot_off_32: trunc(find("agent", "loopserve-noprefix", 32).tpot_mean_ms.mean, 1),
  tpot_on_1: trunc(find("agent", "loopserve", 1).tpot_mean_ms.mean, 1), tpot_on_32: trunc(find("agent", "loopserve", 32).tpot_mean_ms.mean, 1),
  trajectories: spec.trajectories, steps: spec.steps, system_len: spec.system_len.toLocaleString("en-US"),
  requests: agent.runs[0].requests, gpu: agent.meta.hardware.gpu, model: agent.meta.model, dtype: agent.meta.dtype,
  block_size: block, kv_gb: agent.meta.kv_gb,
  vllm_wins: vllmWins.length, vllm_settings: vllm.length,
  vllm_min: trunc(min(vllmWins.map((v) => v.ratio)), 2), vllm_max: trunc(max(vllmWins.map((v) => v.ratio)), 2),
  vllm_version: vllmAgent.meta.vllm,
  share_c1_on: trunc(find("sharegpt", "loopserve", 1).output_tok_s.mean, 1), share_c1_off: trunc(find("sharegpt", "loopserve-noprefix", 1).output_tok_s.mean, 1),
  share_c32_on: trunc(find("sharegpt", "loopserve", 32).output_tok_s.mean, 1), share_c32_off: trunc(find("sharegpt", "loopserve-noprefix", 32).output_tok_s.mean, 1),
  between_min: trunc(-min(between) * 100, 2), between_max: trunc(max(between) * 100, 2),
  gather_min: trunc(min(gatherT4.map((r) => r.ratio)), 2), gather_max: trunc(max(gatherT4.map((r) => r.ratio)), 2),
  stepper_prompt_last: traj[traj.length - 1].prompt.toLocaleString("en-US"),
};

// Parity with Hugging Face generate on the T4 (the last line of each parity log).
function parity(rel) {
  const text = readFileSync(join(repo, rel), "utf8");
  const m = text.match(/(\d+)\/(\d+) prompts token-identical over (\d+) tokens \((\w+), (\w+)\)/);
  if (!m) {
    console.error(`build-data: no parity summary in ${rel}`);
    process.exit(1);
  }
  return { same: +m[1], total: +m[2], tokens: +m[3], device: m[4], dtype: m[5] };
}
const par16 = parity(F.parity16);
const par32 = parity(F.parity32);
fmt.parity = `${par16.same}/${par16.total}`;
fmt.parity32 = `${par32.same}/${par32.total}`;
fmt.parity_tokens = par16.tokens;

// Hero schematic: every step of the first trajectory as a row of KV blocks, drawn at build time so the
// hero needs no JavaScript.
function heroSvg() {
  const bw = 6, gap = 1, rowH = 13, rowGap = 9, left = 58, top = 6;
  const maxBlocks = Math.ceil(traj[traj.length - 1].prompt / block);
  const width = left + maxBlocks * (bw + gap) + 8;
  const height = top + traj.length * (rowH + rowGap);
  let g = "";
  traj.forEach((t, i) => {
    const y = top + i * (rowH + rowGap);
    g += `<text x="0" y="${y + rowH - 3}" class="hs-l">step ${t.step}</text>`;
    const full = Math.floor(t.prompt / block);
    const rest = t.prompt % block;
    const cachedBlocks = t.cached / block;
    let cached = "", fresh = "";
    for (let b = 0; b < full + (rest ? 1 : 0); b++) {
      const x = left + b * (bw + gap);
      const w = b < full ? bw : Math.max(1, (rest / block) * bw);
      const r = `<rect x="${x}" y="${y}" width="${w.toFixed(2)}" height="${rowH}"/>`;
      if (b < cachedBlocks) cached += r; else fresh += r;
    }
    g += `<g class="hs-c">${cached}</g><g class="hs-n">${fresh}</g>`;
  });
  const desc = traj.map((t) => `step ${t.step}: ${t.prompt} prompt tokens, ${t.cached} from cache`).join("; ");
  return `<svg class="hero-svg" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="hs-t hs-d" preserveAspectRatio="xMinYMin meet"><title id="hs-t">Eight prompts of one agent trajectory, as KV blocks of ${block} tokens</title><desc id="hs-d">${desc}</desc>${g}</svg>`;
}

const sources = Object.fromEntries(Object.entries(F).map(([k, rel]) => [k, { path: rel, url: src(rel) }]));
const summary = {
  sha, short, repo: REPO_URL, sources, fmt,
  ablation, s2, vllm, kv: kvRows, s1, gather: gatherRows,
  spec, block_size: block,
};
writeFileSync(join(out, "summary.json"), JSON.stringify(summary));
mkdirSync(join(here, "..", ".gen"), { recursive: true });
writeFileSync(join(here, "..", ".gen", "hero.svg"), heroSvg());
writeFileSync(join(out, "stepper.json"), JSON.stringify({ block_size: block, system_len: spec.system_len, steps: traj, source: sources.agent }));
console.log(`build-data: wrote summary.json and stepper.json (results @ ${short})`);
console.log(fmt);
