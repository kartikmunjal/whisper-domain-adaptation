"""Phase 3 orchestrator: train E and E0 (repo LoRA config unchanged, 5 seeds), score on dev.
Run data_prep/build_select.py first.
Resumable. Test and train-pool calls are never decoded here (PLAN.md section 13)."""
import json, os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
SEEDS = [11, 22, 33, 44, 55]
CK = ROOT / "checkpoints/synth2real"
RES = ROOT / "synth2real/results/phase3"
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
    for arm in ("E", "E0"):
        for s in SEEDS:
            train(arm, s); print("TRAINED", arm, s, flush=True)
    score("E_vs_A", "E", None, "E", "A frozen")
    score("E0_vs_A", "E0", None, "E0", "A frozen")
    score("E_vs_E0", "E", "E0", "E", "E0")      # H3
    score("E_vs_D", "E", "D", "E", "D")         # arm F choice (PLAN.md section 8)
    score("E0_vs_D", "E0", "D", "E0", "D")
    print("PHASE3_DONE", flush=True)


if __name__ == "__main__":
    main()
