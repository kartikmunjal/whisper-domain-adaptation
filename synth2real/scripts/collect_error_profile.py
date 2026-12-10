"""Exploratory: substitution / deletion / insertion profile per adapter on the sealed test manifest,
read from cached predictions (no decoding). Run where .slice_eval_cache lives.
Flags repetition-like outputs: clips whose hypothesis has more than 1.5x the reference words."""
import argparse, json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synth2real.slice_eval.wer import clip_errors
from synth2real.slice_eval.manifest import fingerprint, read_manifest

ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
df = pd.read_parquet(a.manifest); fp = fingerprint(df); refs = dict(zip(df["id"].astype(str), df["sentence"].astype(str)))
out = []
for f in sorted(Path(a.cache).glob("*.json")):
    d = json.loads(f.read_text())
    if d.get("manifest_fingerprint") != fp or not d.get("adapter"):
        continue
    preds = d["predictions"]
    ids = [i for i in refs if i in preds] if isinstance(preds, dict) else None
    if not ids:
        continue
    ce = clip_errors([refs[i] for i in ids], [preds[i] for i in ids])
    nw = [len(preds[i].split()) for i in ids]; rw = [max(1, len(refs[i].split())) for i in ids]
    out.append({"adapter": d["adapter"], "n_ref_words": int(sum(ce.ref_words)), "S": int(sum(ce.substitutions)), "D": int(sum(ce.deletions)),
                "I": int(sum(ce.insertions)), "wer_pct": 100 * float(sum(ce.errors)) / float(sum(ce.ref_words)),
                "n_clips_hyp_gt_1p5x_ref": int(sum(1 for h, r in zip(nw, rw) if h > 1.5 * r)),
                "max_clip_hyp_over_ref": max(h / r for h, r in zip(nw, rw))})
Path(a.out).write_text(json.dumps(out, indent=1)); print(len(out), "adapters")
