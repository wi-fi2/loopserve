"""Draw the throughput and TTFT curves from result files: python scripts/plot_results.py results/t4 docs/t4.png"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STYLE = {"loopserve": ("#1f6feb", "o"), "loopserve-noprefix": ("#8250df", "s"), "hf": ("#cf222e", "^")}
LABEL = {"loopserve": "loopserve", "loopserve-noprefix": "loopserve, prefix cache off", "hf": "HF generate, static batches"}


def main(folder: str, out: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    for col, workload in enumerate(["agent", "sharegpt"]):
        doc = json.loads((Path(folder) / f"{workload}.json").read_text())
        hw = doc["meta"]["hardware"]
        device = f"{hw.get('chip', '')} (MPS)" if hw["device"] == "mps" else hw.get("gpu", hw["device"])
        for engine, (color, marker) in STYLE.items():
            rows = sorted((r for r in doc["runs"] if r["engine"] == engine and "error" not in r), key=lambda r: r["concurrency"])
            if not rows:
                continue
            c = [r["concurrency"] for r in rows]
            kw = dict(color=color, marker=marker, label=LABEL[engine])
            axes[0, col].plot(c, [r["output_tok_s"] for r in rows], **kw)
            axes[1, col].plot(c, [r["ttft_p50_ms"] for r in rows], **kw)
        axes[0, col].set_title(f"{workload} workload, {device}")
        axes[0, col].set_ylabel("output tokens / s")
        axes[1, col].set_ylabel("TTFT p50 (ms, log scale)")
        axes[1, col].set_yscale("log")
        for ax in axes[:, col]:
            ax.set_xscale("log", base=2)
            ax.set_xlabel("concurrent clients")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(frameon=False)
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
