"""Phase 4 orchestrator. Resumable.

1. Cut the sealed test manifest (PLAN.md section 13, 2026-12-09).
2. Build and train arm F: F(N) for N in {10, 25, 50}, seeds 11..55.
3. Decode the test manifest for every system (five adapters each) and write one
   report per contrast under results/phase4/. Predictions are cached per adapter,
   so each adapter is decoded once.
Analysis (Holm, H1 to H4) is a separate script: scripts/analyze_phase4.py.
"""
import os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
SEEDS = [11, 22, 33, 44, 55]
CK = ROOT / "checkpoints/synth2real"
RES = ROOT / "synth2real/results/phase4"
TEST = "synth2real/data/earnings21/test_manifest.parquet"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["PYTHONPATH"] = str(ROOT)


def run(*cmd):
    if subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode:
        raise SystemExit(f"failed: {cmd}")


def dirs(system, s):
    kind, n = system
    if kind == "B": return CK / "armB" / f"n{n}_seed{s}" / "adapter"
    if kind == "F": return CK / "armF" / f"n{n}_seed{s}" / "adapter"
    if kind == "C": return CK / "armC" / f"seed_{s}" / "adapter"
    return CK / kind / f"seed_{s}" / "adapter"


def train_f(n, s):
    out = CK / "armF" / f"n{n}_seed{s}"
    if (out / "adapter").exists():
        return
    run(PY, "synth2real/data_prep/build_f_corpus.py", "--n", n, "--seed", s)
    run(PY, "synth2real/scripts/train_real.py", "--n", n, "--seed", s, "--steps", 100, "--output-dir", out,
        "--synthetic-manifest", f"synth2real/data/synthetic/F/n{n}_seed{s}/synthetic_manifest.parquet")


def score(name, model, ref=None, label=None, ref_label="A frozen"):
    out = RES / f"{name}.json"
    if out.exists():
        return
    args = []
    for s in SEEDS:
        args += ["--adapter", dirs(model, s)]
    r = ["--reference-model", "openai/whisper-small"]
    if ref:
        for s in SEEDS:
            r += ["--reference-adapter", dirs(ref, s)]
    run(PY, "-m", "synth2real.slice_eval", "--manifest", TEST, "--audio-root", "synth2real/data/earnings21",
        "--config", "synth2real/configs/metrics_earnings21.yaml", "--model", "openai/whisper-small", *args, *r,
        "--label", label or name, "--reference-label", ref_label,
        "--cache-dir", "synth2real/.slice_eval_cache", "--batch-size", "4", "--out", out)
    print("SCORED", name, flush=True)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    if not (ROOT / TEST).exists():
        run(PY, "synth2real/data_prep/cut_clips.py", "--partitions", "test", "--selection", "eval_capped", "--name", "test")
    print("TEST_MANIFEST_READY", flush=True)
    for n in (10, 25, 50):
        for s in SEEDS:
            train_f(n, s); print("TRAINED F", n, s, flush=True)
    systems = {"B10": ("B", 10), "B25": ("B", 25), "B50": ("B", 50), "B100": ("B", 100), "C": ("C", 0),
               "C2": ("C2", 0), "D": ("D", 0), "E": ("E", 0), "E0": ("E0", 0),
               "F10": ("F", 10), "F25": ("F", 25), "F50": ("F", 50)}
    # paired contrasts first: they are the primary tests (H1 to H4)
    score("H1_B100_vs_B10", systems["B100"], systems["B10"], "B100", "B10")
    score("H2_D_vs_C2", systems["D"], systems["C2"], "D", "C2")
    score("H3_E_vs_E0", systems["E"], systems["E0"], "E", "E0")
    for n in (10, 25, 50):
        score(f"H4_F{n}_vs_B{n}", systems[f"F{n}"], systems[f"B{n}"], f"F{n}", f"B{n}")
    for name, sysd in systems.items():
        score(f"{name}_vs_A", sysd, None, name)
    print("PHASE4_DECODE_DONE", flush=True)


if __name__ == "__main__":
    main()
