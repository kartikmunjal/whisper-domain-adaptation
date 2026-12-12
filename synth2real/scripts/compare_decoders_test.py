"""v1 decoder vs locked decoder (sil) on Earnings-21 test: per-system WER and flagged-clip counts.
Reads results/v2_bootstrap/per_seed_errors.json (v1) and results/v2_bootstrap_sil/per_seed_errors.json, plus the sil
predictions for the 1.6x-reference-length flag; v1 flags come from the v1 prediction cache is not re-read here: the
flag counts are computed for sil only from predictions, and for v1 from the cache via --v1-flags if available.
Output: results/v2_bootstrap_sil/decoder_comparison.md
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R.parent))
v1 = json.loads((R / "results/v2_bootstrap/per_seed_errors.json").read_text())
sl = json.loads((R / "results/v2_bootstrap_sil/per_seed_errors.json").read_text())
w = np.array(v1["ref_words"], float); assert v1["ids"] == sl["ids"]
from synth2real.slice_eval.manifest import read_manifest
from synth2real.slice_eval.wer import TRANSFORM
df = read_manifest(R / "data/earnings21/test_manifest.parquet"); ids = df["id"].astype(str).tolist()
rw = np.array([len(TRANSFORM(str(t))[0]) for t in df["sentence"]])
def flags(d):
    out = {}
    for f in sorted((R / f"results/v2_redecode_{d}").glob("*__seed*.json")):
        j = json.loads(f.read_text()); n = sum(len(TRANSFORM(j["predictions"][i])[0]) > 1.6 * r for i, r in zip(ids, rw))
        out.setdefault(j["system"], []).append(n)
    return out
fs = flags("sil")
rows = []
for name in sl["systems"]:
    if len(sl["systems"][name]) < 5 and name != "A": continue
    wv = [100 * np.sum(e) / w.sum() for e in v1["systems"][name].values()]; ws = [100 * np.sum(e) / w.sum() for e in sl["systems"][name].values()]
    rows.append({"system": name, "v1_WER_%": round(np.mean(wv), 2), "sil_WER_%": round(np.mean(ws), 2), "diff_pp": round(np.mean(ws) - np.mean(wv), 2),
                 "v1_seed_range": f"{min(wv):.2f}-{max(wv):.2f}", "sil_seed_range": f"{min(ws):.2f}-{max(ws):.2f}", "sil_flagged_clips_sum": int(sum(fs.get(name, [])))})
t = pd.DataFrame(rows); md = "Mean over seeds of overall test WER (11 calls, 254 clips). Flag: hypothesis words > 1.6 x reference words (sil only; v1 flags are in the training-health analysis).\n\n" + t.to_markdown(index=False) + "\n"
(R / "results/v2_bootstrap_sil/decoder_comparison.md").write_text(md); print(md)
