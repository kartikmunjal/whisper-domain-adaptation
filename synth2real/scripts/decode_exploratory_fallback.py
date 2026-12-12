"""EXPLORATORY (PLAN.md section 13, 2026-12-12): re-decode frozen A and B(10, 25, 50, 100) x 5 seeds with the compression-ratio
fallback guard (decoder silfb) on one test set. No training. Refuses to run from a dirty checkout. Resumable.
Usage: decode_exploratory_fallback.py --corpus earnings21|earnings22 [--limit N]
Output: results/v2_exploratory_fallback/<corpus>/<system>__seed<s>.json ({id: hypothesis}, fallback counts, commit, base revision)
"""
import argparse, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).parent))
import decode_dev_candidates as dd

SEEDS = [11, 22, 33, 44, 55]; NS = (10, 25, 50, 100)


def main():
    import librosa, pandas as pd
    ap = argparse.ArgumentParser(); ap.add_argument("--corpus", required=True, choices=["earnings21", "earnings22"]); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    g = lambda *x: subprocess.run(["git", *x], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if g("status", "--porcelain", "-uno"): raise SystemExit("refusing to run: tracked files differ from the commit; use a clean checkout")
    commit = g("rev-parse", "HEAD"); print("RUN_COMMIT", commit, flush=True)
    data = ROOT / "synth2real/data" / a.corpus
    ck = ROOT / ("checkpoints/synth2real" if a.corpus == "earnings21" else "checkpoints/synth2real_e22"); dd.CK = ck
    df = pd.read_parquet(data / "test_manifest.parquet")
    if a.limit: df = df.head(a.limit)
    clips = [librosa.load(str(data / str(p).replace("\\", "/")), sr=dd.SR, mono=True)[0] for p in df["path"]]
    ids = df["id"].astype(str).tolist(); out = ROOT / "synth2real/results/v2_exploratory_fallback" / a.corpus; out.mkdir(parents=True, exist_ok=True)
    order = [("A", None)] + [(f"B{n}", f"armB/n{n}_seed{{s}}") for n in NS]
    for name, pat in order:
        for s in ([0] if pat is None else SEEDS):
            f = out / f"{name}__seed{s}{'__lim' if a.limit else ''}.json"
            if f.exists(): continue
            m, proc = dd.load_model(None if pat is None else ck / pat.format(s=s) / "adapter")
            for k in dd.FB_STATS: dd.FB_STATS[k] = 0
            hyp = dd.decode("silfb", m, proc, clips)
            f.write_text(json.dumps({"decoder": "silfb", "system": name, "seed": s, "git_commit": commit, "base_model_revision": dd.PINNED_REVISION,
                                     "fallback": dict(dd.FB_STATS), "predictions": dict(zip(ids, hyp))}), encoding="utf-8")
            print("DONE", f.name, dd.FB_STATS, flush=True); del m


if __name__ == "__main__":
    main()
