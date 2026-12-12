"""Earnings-22 replication, parts that do not depend on arm D (PLAN.md section 13, amendment of 2026-12-11 "Earnings-22 B-only").
Resumable. Runs only from a clean checkout (tracked files equal to the recorded commit).

  train   B(N), N = 10, 25, 50, 100, seeds 11 22 33 44 55, 100 steps each (20 adapters), repo LoRA config, pinned base-model revision.
  decode  Earnings-22 test manifest with the locked decoder (sil): frozen A once, B(N) x 5 seeds each (21 decodes).
Arms C2, D, E, F and F_m are not run: the D matching check failed twice (PLAN.md section 13).
Analysis is scripts/analyze_earnings22.py. Test audio is not touched by `train`.
"""
import json, os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable; SEEDS = [11, 22, 33, 44, 55]; NS = (10, 25, 50, 100); STEPS = 100
os.environ["S2R_DATA_DIR"] = "data/earnings22"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8"); os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "src")])
CK = ROOT / "checkpoints/synth2real_e22"; RES = ROOT / "synth2real/results/earnings22"
DD = "synth2real/data/earnings22"; TEST = f"{DD}/test_manifest.parquet"


def git_state():
    g = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return g("rev-parse", "HEAD"), bool(g("status", "--porcelain", "-uno"))


def run(*cmd):
    if subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode:
        raise SystemExit(f"failed: {cmd}")


def train_b(n, s):
    out = CK / "armB" / f"n{n}_seed{s}"
    if not (out / "adapter").exists():
        run(PY, "synth2real/scripts/train_real.py", "--n", n, "--seed", s, "--steps", STEPS, "--output-dir", out)


def decode_all(decoder="sil"):
    """Writes results/earnings22/redecode_<decoder>/<system>__seed<s>.json ({id: hypothesis}) with commit and base-model revision."""
    import librosa, pandas as pd
    sys.path.insert(0, str(ROOT / "synth2real/scripts")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
    import decode_dev_candidates as dd
    dd.CK = CK
    df = pd.read_parquet(ROOT / TEST)
    clips = [librosa.load(str(ROOT / DD / str(p).replace("\\", "/")), sr=dd.SR, mono=True)[0] for p in df["path"]]
    ids = df["id"].astype(str).tolist(); out = RES / f"redecode_{decoder}"; out.mkdir(parents=True, exist_ok=True)
    order = [("A", None)] + [(f"B{n}", f"armB/n{n}_seed{{s}}") for n in NS]
    for name, pat in order:
        for s in ([0] if pat is None else SEEDS):
            f = out / f"{name}__seed{s}.json"
            if f.exists(): continue
            m, proc = dd.load_model(None if pat is None else CK / pat.format(s=s) / "adapter")
            hyp = dd.decode(decoder, m, proc, clips)
            f.write_text(json.dumps({"decoder": decoder, "system": name, "seed": s, "git_commit": git_state()[0],
                                     "base_model_revision": dd.PINNED_REVISION, "predictions": dict(zip(ids, hyp))}), encoding="utf-8")
            print("DONE", f.name, flush=True); del m


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    commit, dirty = git_state()
    if dirty:
        raise SystemExit(f"refusing to run: tracked files differ from commit {commit}; run from a clean checkout")
    print("RUN_COMMIT", commit, flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    if stage in ("train", "all"):
        for s in SEEDS:
            for n in NS: train_b(n, s); print("TRAINED B", n, s, flush=True)
        print("TRAIN_DONE", flush=True)
    if stage in ("decode", "all"):
        decode_all("sil"); print("DECODE_DONE", flush=True)


if __name__ == "__main__":
    main()
