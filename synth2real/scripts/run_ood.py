"""Out-of-domain check (PLAN.md section 9, reading fixed in section 13 on 2026-12-10).

Materialises the 24 English clips of corti/med-dictate (evaluation only; Corti
ASR Evaluation Dataset Licence, not redistributed) and scores B(100), F(50) and D
(five seeds each) against frozen Whisper-small. Each clip is its own cluster.
"""
import os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
SEEDS = [11, 22, 33, 44, 55]
CK = ROOT / "checkpoints/synth2real"
RES = ROOT / "synth2real/results/ood"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8"); os.environ["PYTHONPATH"] = str(ROOT)
MAN = "data/med_dictate_eval/eval_en_manifest.parquet"


def run(*cmd):
    if subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode:
        raise SystemExit(f"failed: {cmd}")


def main():
    RES.mkdir(parents=True, exist_ok=True)
    if not (ROOT / MAN).exists():
        run(PY, "scripts/prepare_med_dictate_eval.py")
    print("OOD_MANIFEST_READY", flush=True)
    systems = {"B100": lambda s: CK / "armB" / f"n100_seed{s}" / "adapter",
               "F50": lambda s: CK / "armF" / f"n50_seed{s}" / "adapter",
               "D": lambda s: CK / "D" / f"seed_{s}" / "adapter"}
    for name, f in systems.items():
        out = RES / f"{name}_vs_A.json"
        if out.exists():
            continue
        args = []
        for s in SEEDS:
            args += ["--adapter", f(s)]
        run(PY, "-m", "synth2real.slice_eval", "--manifest", MAN, "--audio-root", ".",
            "--config", "synth2real/configs/metrics_earnings21.yaml", "--model", "openai/whisper-small", *args,
            "--reference-model", "openai/whisper-small", "--label", name, "--reference-label", "A frozen",
            "--cache-dir", "synth2real/.slice_eval_cache", "--batch-size", "4", "--out", out)
        print("SCORED", name, flush=True)
    print("OOD_DONE", flush=True)


if __name__ == "__main__":
    main()
