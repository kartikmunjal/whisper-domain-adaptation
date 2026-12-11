"""Earnings-22 replication orchestrator (PLAN.md section 13, v2 item 7). Resumable.

Stages (each skips finished work):
  train   B(N) N=10,25,50 x 5 seeds, 100 steps; C2 and D x 5 seeds (repo LoRA config, synthetic only);
          F corpus per (N, seed) then F_m(N) x 5 seeds, 200 steps, 50% real / 50% synthetic.
  decode  test partition with the locked decoder (v1 pipeline, 30 s / 5 s), reports for
          H2 (D vs C2) and F_m(N) vs B(N), plus each system vs frozen A.
Analysis is a separate script (scripts/analyze_earnings22.py). Test audio is not decoded in `train`.
Set S2R_DATA_DIR=data/earnings22 and S2R_SYNTH_DIR=data/synthetic_e22 (this script sets them).
"""
import os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable; SEEDS = [11, 22, 33, 44, 55]; NS = (10, 25, 50)
os.environ["S2R_DATA_DIR"] = "data/earnings22"; os.environ["S2R_SYNTH_DIR"] = "data/synthetic_e22"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8"); os.environ["PYTHONPATH"] = str(ROOT)
CK = ROOT / "checkpoints/synth2real_e22"; RES = ROOT / "synth2real/results/earnings22"
DD = "synth2real/data/earnings22"; SYN = "synth2real/data/synthetic_e22"
TEST = f"{DD}/test_manifest.parquet"


def run(*cmd):
    if subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode:
        raise SystemExit(f"failed: {cmd}")


def train_b(n, s):
    out = CK / "armB" / f"n{n}_seed{s}"
    if not (out / "adapter").exists():
        run(PY, "synth2real/scripts/train_real.py", "--n", n, "--seed", s, "--steps", 100, "--output-dir", out)


def train_syn(arm, s):
    out = CK / arm / f"seed_{s}"
    if not (out / "adapter").exists():
        run(PY, "scripts/run_finetune.py", "--config", "configs/financial_finetune.yaml",
            "--train_manifest", f"{SYN}/{arm}/train_manifest.parquet", "--eval_manifest", f"{SYN}/{arm}/validation_manifest.parquet",
            "--output_dir", out, "--seed", s)


def train_fm(n, s):
    out = CK / "armFm" / f"n{n}_seed{s}"
    if (out / "adapter").exists():
        return
    f = ROOT / SYN / "F" / f"n{n}_seed{s}" / "synthetic_manifest.parquet"
    if not f.exists():
        run(PY, "synth2real/data_prep/build_f_corpus.py", "--n", n, "--seed", s)
    run(PY, "synth2real/scripts/train_real.py", "--n", n, "--seed", s, "--steps", 200, "--output-dir", out,
        "--synthetic-manifest", f, "--synthetic-share", 0.5)


def adapters(kind, n=None):
    return [CK / ({"B": "armB", "Fm": "armFm"}.get(kind, kind)) / (f"n{n}_seed{s}" if n else f"seed_{s}") / "adapter" for s in SEEDS]


def score(name, model, ref, label, ref_label):
    out = RES / f"{name}.json"
    if out.exists():
        return
    a = []
    for ad in model: a += ["--adapter", ad]
    r = ["--reference-model", "openai/whisper-small"]
    for ad in (ref or []): r += ["--reference-adapter", ad]
    run(PY, "-m", "synth2real.slice_eval", "--manifest", TEST, "--audio-root", DD,
        "--config", "synth2real/configs/metrics_earnings22.yaml", "--model", "openai/whisper-small", *a, *r,
        "--label", label, "--reference-label", ref_label,
        "--cache-dir", "synth2real/.slice_eval_cache_e22", "--batch-size", "4", "--out", out)
    print("SCORED", name, flush=True)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    RES.mkdir(parents=True, exist_ok=True)
    if stage in ("train", "all"):
        for s in SEEDS:
            for n in NS: train_b(n, s); print("TRAINED B", n, s, flush=True)
            for arm in ("C2", "D"): train_syn(arm, s); print("TRAINED", arm, s, flush=True)
            for n in NS: train_fm(n, s); print("TRAINED Fm", n, s, flush=True)
        print("TRAIN_DONE", flush=True)
    if stage in ("decode", "all"):
        score("H2_D_vs_C2", adapters("D"), adapters("C2"), "D", "C2")
        for n in NS: score(f"H4m_Fm{n}_vs_B{n}", adapters("Fm", n), adapters("B", n), f"Fm{n}", f"B{n}")
        for name, ad in [("C2", adapters("C2")), ("D", adapters("D"))] + [(f"B{n}", adapters("B", n)) for n in NS] + [(f"Fm{n}", adapters("Fm", n)) for n in NS]:
            score(f"{name}_vs_A", ad, None, name, "A frozen")
        print("DECODE_DONE", flush=True)


if __name__ == "__main__":
    main()
