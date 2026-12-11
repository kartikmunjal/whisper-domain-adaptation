"""v2: re-decode the Earnings-21 TEST manifest with the locked decoder (PLAN.md section 13, 2026-12-11).
Same adapters as v1, no retraining. Resumable; priority order = primary-contrast arms first.
Writes results/v2_redecode_<decoder>/<system>__seed<s>.json ({id: hypothesis}).
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).parent))
import decode_dev_candidates as dd

ORDER = [("A", None), ("B10", "armB/n10_seed{s}"), ("B25", "armB/n25_seed{s}"), ("B50", "armB/n50_seed{s}"), ("B100", "armB/n100_seed{s}"),
         ("C2", "C2/seed_{s}"), ("D", "D/seed_{s}"), ("E", "E/seed_{s}"), ("E0", "E0/seed_{s}"),
         ("F10", "armF/n10_seed{s}"), ("F25", "armF/n25_seed{s}"), ("F50", "armF/n50_seed{s}"),
         ("Fm10", "armFm/n10_seed{s}"), ("Fm25", "armFm/n25_seed{s}"), ("Fm50", "armFm/n50_seed{s}"), ("C", "armC/seed_{s}")]


def main():
    import librosa, pandas as pd
    ap = argparse.ArgumentParser(); ap.add_argument("--decoder", default="sil"); a = ap.parse_args()
    df = pd.read_parquet(ROOT / "synth2real/data/earnings21/test_manifest.parquet")
    clips = [librosa.load(str(dd.AUDIO / str(p).replace("\\", "/")), sr=dd.SR, mono=True)[0] for p in df["path"]]
    ids = df["id"].astype(str).tolist(); out = ROOT / f"synth2real/results/v2_redecode_{a.decoder}"; out.mkdir(parents=True, exist_ok=True)
    for name, pat in ORDER:
        for s in ([0] if pat is None else dd.SEEDS):
            f = out / f"{name}__seed{s}.json"
            if f.exists(): continue
            adapter = None if pat is None else dd.CK / pat.format(s=s) / "adapter"
            m, proc = dd.load_model(adapter)
            hyp = dd.decode(a.decoder, m, proc, clips)
            f.write_text(json.dumps({"decoder": a.decoder, "system": name, "seed": s, "predictions": dict(zip(ids, hyp))}), encoding="utf-8")
            print("DONE", f.name, flush=True); del m


if __name__ == "__main__":
    main()
