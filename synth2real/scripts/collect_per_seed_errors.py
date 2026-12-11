"""Per-seed, per-clip word errors on the Earnings-21 test manifest, read from the
prediction cache written by the v1 runs (no decoding). Needed by the v2 two-level
bootstrap. Run where the cache lives (norgate).
Output: results/v2_bootstrap/per_seed_errors.json
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from synth2real.slice_eval.manifest import read_manifest, fingerprint
from synth2real.slice_eval.transcribe import cache_key
from synth2real.slice_eval.wer import clip_errors

CK = ROOT / "checkpoints/synth2real"; CACHE = ROOT / "synth2real/.slice_eval_cache"
OUT = ROOT / "synth2real/results/v2_bootstrap"
SEEDS = [11, 22, 33, 44, 55]
SYSTEMS = {"B10": "armB/n10_seed{s}", "B25": "armB/n25_seed{s}", "B50": "armB/n50_seed{s}", "B100": "armB/n100_seed{s}",
           "C": "armC/seed_{s}", "C2": "C2/seed_{s}", "D": "D/seed_{s}", "E": "E/seed_{s}", "E0": "E0/seed_{s}",
           "F10": "armF/n10_seed{s}", "F25": "armF/n25_seed{s}", "F50": "armF/n50_seed{s}",
           "Fm10": "armFm/n10_seed{s}", "Fm25": "armFm/n25_seed{s}", "Fm50": "armFm/n50_seed{s}"}
df = read_manifest(ROOT / "synth2real/data/earnings21/test_manifest.parquet")
fp = fingerprint(df); refs = df["sentence"].astype(str).tolist(); ids = df["id"].astype(str).tolist()
decode = {"chunk_s": 30.0, "stride_s": 5.0, "lang": "en"}
out = {"ids": ids, "call_id": df["call_id"].astype(str).tolist(), "is_domain": df["is_domain"].astype(bool).tolist(),
       "manifest_fingerprint": fp, "systems": {}}
def errs(adapter):
    f = CACHE / f"{cache_key('openai/whisper-small', adapter, fp, decode)}.json"
    if not f.is_file(): return None
    p = json.loads(f.read_text(encoding="utf-8"))["predictions"]
    ce = clip_errors(refs, [p[i] for i in ids]); return ce
a = errs(None); out["ref_words"] = [int(x) for x in a.ref_words]
out["systems"]["A"] = {"0": [int(x) for x in a.errors]}
missing = []
for name, pat in SYSTEMS.items():
    out["systems"][name] = {}
    for s in SEEDS:
        ad = str(CK / pat.format(s=s) / "adapter")
        ce = errs(ad)
        if ce is None: missing.append((name, s)); continue
        out["systems"][name][str(s)] = [int(x) for x in ce.errors]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "per_seed_errors.json").write_text(json.dumps(out))
print("missing", missing)
print({k: len(v) for k, v in out["systems"].items()})
