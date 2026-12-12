"""Earnings-22 replication orchestrator (PLAN.md section 13, v2 item 7). Resumable.

Stages (each skips finished work):
  train   B(N) N=10,25,50 x 5 seeds, 100 steps; C2 and D x 5 seeds (repo LoRA config, synthetic only);
          F corpus per (N, seed) then F_m(N) x 5 seeds, 200 steps, 50% real / 50% synthetic.
  decode  test partition with the locked decoder (sil), per-seed hypotheses for A, B, C2, D, F_m.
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


def git_state():
    g = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return g("rev-parse", "HEAD"), bool(g("status", "--porcelain", "-uno"))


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


def decode_all(decoder="sil"):
    """Locked decoder (PLAN.md section 13, 2026-12-11) on the Earnings-22 test manifest, all primary systems.
    Writes results/earnings22/redecode_<decoder>/<system>__seed<s>.json ({id: hypothesis}). Resumable."""
    import json, librosa, pandas as pd
    sys.path.insert(0, str(ROOT / "synth2real/scripts")); sys.path.insert(0, str(ROOT))
    import decode_dev_candidates as dd
    dd.CK = CK
    df = pd.read_parquet(ROOT / TEST)
    clips = [librosa.load(str(ROOT / DD / str(p).replace("\\", "/")), sr=dd.SR, mono=True)[0] for p in df["path"]]
    ids = df["id"].astype(str).tolist(); out = RES / f"redecode_{decoder}"; out.mkdir(parents=True, exist_ok=True)
    order = [("A", None)] + [(f"B{n}", f"armB/n{n}_seed{{s}}") for n in NS] + [("C2", "C2/seed_{s}"), ("D", "D/seed_{s}")] \
        + [(f"Fm{n}", f"armFm/n{n}_seed{{s}}") for n in NS]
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
            for arm in ("C2", "D"): train_syn(arm, s); print("TRAINED", arm, s, flush=True)
            for n in NS: train_fm(n, s); print("TRAINED Fm", n, s, flush=True)
        print("TRAIN_DONE", flush=True)
    if stage in ("decode", "all"):
        decode_all("sil")
        print("DECODE_DONE", flush=True)


if __name__ == "__main__":
    main()
