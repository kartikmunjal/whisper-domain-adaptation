"""Exploratory: which test clips drive the bimodal seeds? For each arm, compare per-clip insertion counts between
the seeds with the highest and lowest insertion totals (cached predictions only)."""
import argparse, json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synth2real.slice_eval.wer import clip_errors
from synth2real.slice_eval.manifest import fingerprint
ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
df = pd.read_parquet(a.manifest); fp = fingerprint(df); ids = [str(i) for i in df["id"]]; refs = dict(zip(ids, df["sentence"].astype(str)))
dur = dict(zip(ids, df["duration_seconds"])); per = {}
for f in Path(a.cache).glob("*.json"):
    d = json.loads(f.read_text())
    if d.get("manifest_fingerprint") != fp or not d.get("adapter"):
        continue
    p = d["predictions"]; ce = clip_errors([refs[i] for i in ids], [p[i] for i in ids])
    per[d["adapter"]] = {i: (int(ins), int(dele), len(refs[i].split()), len(p[i].split())) for i, ins, dele in zip(ids, ce.insertions, ce.deletions)}
json.dump({"per_clip": per, "duration": dur}, open(a.out, "w"))
print(len(per), "adapters")
