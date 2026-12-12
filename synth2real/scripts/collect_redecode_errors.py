"""Per-seed per-clip errors of the locked-decoder re-decode of Earnings-21 test, in the format of
results/v2_bootstrap/per_seed_errors.json (so scripts/analyze_two_level.py runs unchanged).
Usage: collect_redecode_errors.py --decoder sil
"""
import argparse, json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from synth2real.slice_eval.manifest import read_manifest, fingerprint
from synth2real.slice_eval.wer import clip_errors
ap = argparse.ArgumentParser(); ap.add_argument("--decoder", default="sil"); a = ap.parse_args()
R = ROOT / "synth2real/results"; src = R / f"v2_redecode_{a.decoder}"
df = read_manifest(ROOT / "synth2real/data/earnings21/test_manifest.parquet")
ids = df["id"].astype(str).tolist(); refs = df["sentence"].astype(str).tolist()
out = {"ids": ids, "call_id": df["call_id"].astype(str).tolist(), "is_domain": df["is_domain"].astype(bool).tolist(),
       "manifest_fingerprint": fingerprint(df), "decoder": a.decoder, "systems": {}}
flags = {}
for f in sorted(src.glob("*__seed*.json")):
    j = json.loads(f.read_text()); ce = clip_errors(refs, [j["predictions"][i] for i in ids])
    out["ref_words"] = [int(x) for x in ce.ref_words]
    out["systems"].setdefault(j["system"], {})[str(j["seed"])] = [int(x) for x in ce.errors]
d = R / f"v2_bootstrap_{a.decoder}"; d.mkdir(exist_ok=True); (d / "per_seed_errors.json").write_text(json.dumps(out))
print({k: len(v) for k, v in out["systems"].items()})
