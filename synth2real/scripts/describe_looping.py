"""EXPLORATORY (PLAN.md section 13, 2026-12-12, part a): describe the looping from EXISTING sil decodes. No decoding, no training.
Flag = hypothesis words > 1.6 x reference words (locked definition). Bins and the short/disfluent definition are fixed in the plan note.
Writes results/v2_exploratory_looping/describe_looping.{json,md}.
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; R = ROOT / "synth2real"; sys.path.insert(0, str(ROOT))
from synth2real.slice_eval.wer import TRANSFORM
CORP = {"Earnings-21": ("earnings21", R / "results/v2_redecode_sil"), "Earnings-22": ("earnings22", R / "results/earnings22/redecode_sil")}
DISFL = re.compile(r"(\b\w+-(?=\s|$))|\b(uh|um|hmm|mm|inaudible)\b", re.I)
BINS = [("under 5 s", 0, 5), ("5 to 30 s", 5, 30.0001), ("over 30 s", 30.0001, 1e9)]


def arm_key(name):
    m = re.match(r"([A-Za-z0-9]+?)(\d+)?$", name); return name
def pct(a, b): return f"{100 * a / b:.1f}% ({a}/{b})" if b else "n/a"


out, L = {}, ["# Exploratory: description of decoding loops from existing sil decodes (2026-12-12)", "",
              "EXPLORATORY, not preregistered beyond the plan note. Flag: hypothesis words above 1.6 times reference words. No decoding or training was done for this.", ""]
for label, (d, src) in CORP.items():
    man = pd.read_parquet(R / "data" / d / "test_manifest.parquet"); ids = man["id"].astype(str).tolist()
    ref = man["sentence"].astype(str).tolist(); rw = np.array([len(TRANSFORM(t)[0]) for t in ref]); dur = man["duration_seconds"].to_numpy(float)
    short = rw <= 15; disfl = np.array([bool(DISFL.search(t)) for t in ref])
    cat = np.where(short & disfl, "short disfluent (<=15 words)", np.where(short, "short fluent (<=15 words)", "longer (>15 words)"))
    files = sorted(src.glob("*__seed*.json")); flags = {}
    for f in files:
        j = json.loads(f.read_text()); h = np.array([len(TRANSFORM(j["predictions"][i])[0]) for i in ids])
        flags.setdefault(j["system"], []).append(h > 1.6 * rw)
    sysnames = sorted(flags, key=lambda s: (s[0], int(re.sub(r"\D", "", s) or 0), s))
    L += [f"## {label} test ({len(ids)} clips, {len(files)} decodes)", "", "### a(i) flagged-decode rate by arm and N (flagged decodes / all decodes of that arm)", "",
          "| system | decodes | flagged decodes | rate | distinct clips ever flagged |", "|---|---:|---:|---:|---:|"]
    rows = {}
    for s in sysnames:
        M = np.array(flags[s]); rows[s] = {"decodes": int(M.size), "flagged": int(M.sum()), "distinct": int(M.any(0).sum())}
        L.append(f"| {s} | {M.size} | {M.sum()} | {100 * M.sum() / M.size:.2f}% | {M.any(0).sum()} |")
    out[label] = {"by_system": rows}
    for title, key, groups in (("a(ii) by clip duration", "duration", [(n, (dur >= lo) & (dur < hi)) for n, lo, hi in BINS]),
                               ("a(iii) by reference type", "reftype", [(c, cat == c) for c in ("short disfluent (<=15 words)", "short fluent (<=15 words)", "longer (>15 words)")])):
        L += ["", f"### {title} (flagged decodes / decodes, by system group)", "", "| group | clips | A | B10 | B25 | B50 | B100 | all other arms |", "|---|---:|---|---|---|---|---|---|"]
        out[label][key] = {}
        for gname, gm in groups:
            if not gm.any(): L.append(f"| {gname} | 0 | | | | | | |"); continue
            cells = []
            for grp in (["A"], ["B10"], ["B25"], ["B50"], ["B100"], [s for s in sysnames if s not in ("A", "B10", "B25", "B50", "B100")]):
                mats = [np.array(flags[s])[:, gm] for s in grp if s in flags]
                tot = sum(m.size for m in mats); fl = sum(int(m.sum()) for m in mats); cells.append(pct(fl, tot))
            out[label][key][gname] = {"clips": int(gm.sum()), "cells": cells}
            L.append(f"| {gname} | {int(gm.sum())} | " + " | ".join(cells) + " |")
    tp = pd.read_parquet(R / "data" / d / "train_pool_short_manifest.parquet"); td = tp["duration_seconds"].to_numpy(float)
    q = lambda x: {"n": len(x), "mean": float(np.mean(x)), "p10": float(np.quantile(x, .1)), "p25": float(np.quantile(x, .25)), "median": float(np.median(x)),
                   "p75": float(np.quantile(x, .75)), "p90": float(np.quantile(x, .9)), "max": float(np.max(x)), "share_over_30s": float((x > 30).mean())}
    out[label]["durations_s"] = {"train_pool_short": q(td), "test": q(dur)}
    L += ["", "### a(iv) clip duration (s): train-pool short clips against test clips", "", "| set | n | mean | p10 | p25 | median | p75 | p90 | max | share over 30 s |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, v in out[label]["durations_s"].items():
        L.append(f"| {n} | {v['n']} | {v['mean']:.1f} | {v['p10']:.1f} | {v['p25']:.1f} | {v['median']:.1f} | {v['p75']:.1f} | {v['p90']:.1f} | {v['max']:.1f} | {100 * v['share_over_30s']:.1f}% |")
    L.append("")
d = R / "results/v2_exploratory_looping"; d.mkdir(exist_ok=True)
(d / "describe_looping.json").write_text(json.dumps(out, indent=2)); (d / "describe_looping.md").write_text("\n".join(L)); print("\n".join(L))
