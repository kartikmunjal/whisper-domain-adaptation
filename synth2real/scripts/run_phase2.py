"""Phase 2 orchestrator: train C2 and D (repo LoRA config unchanged, 5 seeds), score on dev.
Resumable. Test and train-pool calls are never decoded here (PLAN.md section 13)."""
import json, os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
SEEDS = [11, 22, 33, 44, 55]
CK = ROOT / "checkpoints/synth2real"
RES = ROOT / "synth2real/results/phase2"
DEV = "synth2real/data/earnings21/dev_manifest.parquet"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def run(*cmd):
    if subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode:
        raise SystemExit(f"failed: {cmd}")


def train(arm, seed):
    out = CK / arm / f"seed_{seed}"
    if (out / "adapter").exists():
        return
    d = f"synth2real/data/synthetic/{arm}"
    run(PY, "scripts/run_finetune.py", "--config", "configs/financial_finetune.yaml",
        "--train_manifest", f"{d}/train_manifest.parquet", "--eval_manifest", f"{d}/validation_manifest.parquet",
        "--output_dir", out, "--seed", seed)


def ads(arm, flag="--adapter"):
    a = []
    for s in SEEDS:
        a += [flag, CK / arm / f"seed_{s}" / "adapter"]
    return a


def score(name, model_arm, ref_arm, label, ref_label):
    out = RES / f"{name}.json"
    if out.exists():
        return
    ref = ["--reference-model", "openai/whisper-small"] + (ads(ref_arm, "--reference-adapter") if ref_arm else [])
    run(PY, "-m", "synth2real.slice_eval", "--manifest", DEV, "--audio-root", "synth2real/data/earnings21",
        "--config", "synth2real/configs/metrics_earnings21.yaml", "--model", "openai/whisper-small",
        *ads(model_arm), *ref, "--label", label, "--reference-label", ref_label,
        "--cache-dir", "synth2real/.slice_eval_cache", "--batch-size", "4", "--out", out)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    for arm in ("C2", "D"):
        for s in SEEDS:
            train(arm, s); print("TRAINED", arm, s, flush=True)
    score("C2_vs_A", "C2", None, "C2", "A frozen")
    score("D_vs_A", "D", None, "D", "A frozen")
    score("D_vs_C2", "D", "C2", "D", "C2")
    print("SCORED_D_C2", flush=True)
    score("D_vs_C", "D", "armC", "D", "C")
    print("PHASE2_DONE", flush=True)


if __name__ == "__main__":
    main()
