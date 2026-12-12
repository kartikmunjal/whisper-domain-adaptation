"""H4 sensitivity analysis (PLAN.md section 13, entry 2026-12-10). Not confirmatory.

Trains F_m(N): the N real clips of B(N) plus the same synthetic corpus as F(N), 200 optimizer
steps, 50% real / 50% synthetic examples (real exposure matched to B at 100 steps), then decodes
the already-open test manifest and writes reports under results/sensitivity/. Resumable.
"""
import os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
SEEDS = [11, 22, 33, 44, 55]
CK = ROOT / "checkpoints/synth2real"
RES = ROOT / "synth2real/results/sensitivity"
TEST = "synth2real/data/earnings21/test_manifest.parquet"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8"); os.environ["PYTHONPATH"] = str(ROOT)


def run(*cmd):
    if subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode:
        raise SystemExit(f"failed: {cmd}")


def adapter(kind, n, s):
    return CK / {"B": "armB", "F": "armF", "Fm": "armFm"}[kind] / f"n{n}_seed{s}" / "adapter"


def train(n, s):
    out = CK / "armFm" / f"n{n}_seed{s}"
    if (out / "adapter").exists():
        return
    syn = ROOT / f"synth2real/data/synthetic/F/n{n}_seed{s}/synthetic_manifest.parquet"
    if not syn.exists():
        raise SystemExit(f"missing F corpus {syn}; it is not regenerated here")
    run(PY, "synth2real/scripts/train_real.py", "--n", n, "--seed", s, "--steps", 200, "--output-dir", out,
        "--synthetic-manifest", syn, "--synthetic-share", 0.5)


def score(name, kind, ref_kind, n, label, ref_label):
    out = RES / f"{name}.json"
    if out.exists():
        return
    args, ref = [], []
    for s in SEEDS:
        args += ["--adapter", adapter(kind, n, s)]
        ref += ["--reference-adapter", adapter(ref_kind, n, s)]
    run(PY, "-m", "synth2real.slice_eval", "--manifest", TEST, "--audio-root", "synth2real/data/earnings21",
        "--config", "synth2real/configs/metrics_earnings21.yaml", "--model", "openai/whisper-small", *args,
        "--reference-model", "openai/whisper-small", *ref, "--label", label, "--reference-label", ref_label,
        "--cache-dir", "synth2real/.slice_eval_cache", "--batch-size", "4", "--out", out)
    print("SCORED", name, flush=True)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    for n in (10, 25, 50):
        for s in SEEDS:
            train(n, s); print("TRAINED Fm", n, s, flush=True)
    for n in (10, 25, 50):
        score(f"SENS_Fm{n}_vs_B{n}", "Fm", "B", n, f"Fm{n}", f"B{n}")
        score(f"SENS_Fm{n}_vs_F{n}", "Fm", "F", n, f"Fm{n}", f"F{n}")
    print("SENSITIVITY_DONE", flush=True)


if __name__ == "__main__":
    main()
