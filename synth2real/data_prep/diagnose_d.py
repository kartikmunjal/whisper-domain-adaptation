"""Diagnosis of the Earnings-22 arm D matching-check failure (PLAN.md section 13, 2026-12-11 amendment).
Reads existing corpora only; trains nothing, decodes nothing, touches no test audio.
Compares real train-pool clips with the D and C2 train clips on the same measurements
(frame rule of build_synth.real_pause_stats: silent = frame level < peak - 40 dB, 10 ms frames, pauses >= MIN_PAUSE_FRAMES).
Usage: diagnose_d.py --synth-dir synth2real/data/synthetic_e22 [--data-dir synth2real/data/earnings22] --out FILE.json
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parents[1]; REPO = HERE.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(Path(__file__).parent))
import build_synth as bs

ap = argparse.ArgumentParser()
ap.add_argument("--synth-dir", required=True); ap.add_argument("--data-dir", default="synth2real/data/earnings22"); ap.add_argument("--out", required=True)
a = ap.parse_args()
real = pd.read_parquet(REPO / a.data_dir / "train_pool_short_manifest.parquet")


def summarise(name, df, root):
    s = bs.real_pause_stats(df, root)
    dur = np.array([bs.load_audio(root / str(p).replace("\\", "/")).shape[0] / bs.SR for p in df["path"]])
    sf = np.array(s["silence_fraction"]); inter = np.array(s["interior_s"])
    n_inter = s["interior_pauses_per_clip"] * s["n_clips"]
    speech = dur * (1 - sf)
    return {"name": name, "n_clips": s["n_clips"], "duration_median_s": float(np.median(dur)),
            "silence_fraction_median": float(np.median(sf)), "silence_fraction_mean": float(np.mean(sf)),
            "speech_s_median": float(np.median(speech)),
            "leading_s_mean": float(np.mean(s["leading_s"])), "trailing_s_mean": float(np.mean(s["trailing_s"])),
            "interior_pauses_per_clip": s["interior_pauses_per_clip"],
            "interior_pauses_per_speech_s": float(n_inter / speech.sum()),
            "interior_pause_mean_s": float(inter.mean()), "interior_pause_median_s": float(np.median(inter)),
            "interior_total_s_per_clip_mean": float(inter.sum() / s["n_clips"]),
            "edge_total_s_per_clip_mean": float(np.mean(s["leading_s"]) + np.mean(s["trailing_s"])),
            "median_gap_db": s["median_gap_db"]}, sf


rows, sfs = [], {}
r0, sfs["real"] = summarise("real train-pool", real, REPO / a.data_dir); rows.append(r0)
for arm in ("D", "C2"):
    m = pd.read_parquet(REPO / a.synth_dir / arm / "train_manifest.parquet")
    r, sfs[arm] = summarise(arm, m, REPO); rows.append(r)
    if arm == "D":
        r["pieces_per_clip_mean"] = float(m["n_pieces"].mean())
        r["pieces_per_clip_median"] = float(m["n_pieces"].median())
real_set = real.copy()
out = {"rows": rows, "cliffs_delta_vs_real": {k: bs.cliffs_delta(v, sfs["real"]) for k, v in sfs.items() if k != "real"},
       "real_interior_pause_quantiles_s": [float(x) for x in np.quantile(bs.real_pause_stats(real, REPO / a.data_dir)["interior_s"], [.1, .25, .5, .75, .9])]}
Path(a.out).write_text(json.dumps(out, indent=2))
print(pd.DataFrame(rows).set_index("name").T.to_string()); print(out["cliffs_delta_vs_real"], out["real_interior_pause_quantiles_s"])
