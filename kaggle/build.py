"""Package the committed source and kaggle/plan.txt into a Kaggle script kernel.

    python kaggle/build.py --user <kaggle-username>
    kaggle kernels push -p kaggle/build --accelerator NvidiaTeslaT4
    kaggle kernels status <kaggle-username>/loopserve-bench
    kaggle kernels output <kaggle-username>/loopserve-bench -p kaggle/build/out

The kernel installs the embedded source (Kaggle's own torch and transformers are used), downloads
the model from the Hugging Face Hub, and runs each line of plan.txt: a loopserve command, or a
shell command when the line starts with ``!`` (run from /kaggle/working, with the source in
loopserve-src/). Only committed files are packed (git archive HEAD), so a result can be traced to
a commit.
"""

import argparse
import base64
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RUNNER = r"""
import base64, io, os, shlex, subprocess, sys, tarfile, time
COMMIT = {commit!r}
PLAN = {plan!r}
SRC = "{src}"

work = "/kaggle/working"
src = os.path.join(work, "loopserve-src")
tarfile.open(fileobj=io.BytesIO(base64.b64decode(SRC)), mode="r:gz").extractall(src)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", src], check=True)
os.makedirs(os.path.join(work, "results"), exist_ok=True)
subprocess.run(["nvidia-smi"])
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, flush=True)
env = dict(os.environ, LOOPSERVE_COMMIT=COMMIT, CUDA_VISIBLE_DEVICES="0")
for line in PLAN:
    args, _, out = line.partition(" > ")
    if args.startswith("!"):
        cmd = ["bash", "-c", args[1:].strip()]
        print("\n$", args[1:].strip(), flush=True)
    else:
        cmd = [sys.executable, "-m", "loopserve.cli", *shlex.split(args)]
        print("\n$ loopserve", args, flush=True)
    t0 = time.time()
    with open(os.path.join(work, out.strip()), "w") if out else open(os.devnull, "w") as sink:
        p = subprocess.Popen(cmd, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for chunk in p.stdout:
            print(chunk, end="", flush=True)
            if out:
                sink.write(chunk)
        p.wait()
    print(f"[exit {{p.returncode}} after {{time.time() - t0:.0f}} s]", flush=True)
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="your Kaggle username")
    ap.add_argument("--slug", default="loopserve-bench")
    ap.add_argument("--plan", default=str(ROOT / "kaggle" / "plan.txt"))
    a = ap.parse_args()

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    packed = ["src", "pyproject.toml", "README.md", "LICENSE", "scripts", "kaggle/vllm.sh"]
    dirty = subprocess.run(["git", "status", "--porcelain", *packed], cwd=ROOT, capture_output=True, text=True).stdout
    if dirty.strip():
        raise SystemExit(f"commit {', '.join(packed)} first: the kernel packs HEAD, not the working tree")
    tar = subprocess.run(
        ["git", "archive", "--format=tar.gz", "HEAD", *packed],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    plan = [ln.strip() for ln in Path(a.plan).read_text().splitlines() if ln.strip() and not ln.startswith("#")]

    out = ROOT / "kaggle" / "build"
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(RUNNER.format(commit=commit, plan=plan, src=base64.b64encode(tar).decode()))
    meta = {
        "id": f"{a.user}/{a.slug}",
        "title": a.slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out} for commit {commit} ({len(tar)} bytes of source, {len(plan)} commands)")


if __name__ == "__main__":
    main()
