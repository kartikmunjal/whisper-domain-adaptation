#!/usr/bin/env python3
"""Build the Earnings-21 turn table and the call-disjoint split (no audio needed).

Everything comes from two pinned public sources:
  * Rev speech-datasets (references: .nlp transcripts, .rttm diarisation, file metadata)
  * the clip rule below, applied identically to every call.

A "turn" is a complete speaker turn: a maximal run of tokens by one speaker in
the .nlp file, matched to the corresponding run of RTTM segments. The .nlp
files carry no word timestamps, so turn boundaries are the only usable timing.
A call is "aligned" only if the .nlp and RTTM speaker-run sequences are
identical; the other calls are excluded, not repaired (see PLAN.md, section 3).

Outputs (under --output-dir):
  turns.parquet   every eligible turn of every aligned call
  splits.json     call -> partition, selection rule, counts, fingerprints
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path

import pandas as pd

REF_REPO = "revdotcom/speech-datasets"
REF_REVISION = "c05ab6fd8b4b627d123c922a22a39e993dd37635"   # same pin as the earlier study
HF_DATASET, HF_REVISION = "Revai/earnings21", "33b26fbc8bb1e1ab1815d89867c65f13ffdb7422"
RAW = f"https://raw.githubusercontent.com/{REF_REPO}/{REF_REVISION}/earnings21"

SPLIT_SEED = 20261208
MIN_TURN_S, MAX_TURN_S, MIN_WORDS = 5.0, 300.0, 8
TRAIN_CLIP_MAX_S = 30.0                  # Whisper window; training clips must fit
TRAIN_POOL_MIN_SHORT_CLIPS = 200         # 2x the largest budget (100) so seeds can differ
N_DEV_CALLS = 4
PER_CALL_CAP = 25                        # evaluation turns per call (domain turns always kept)


def fetch(url: str, cache: Path) -> str:
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        with urllib.request.urlopen(url) as response:
            cache.write_bytes(response.read())
    return cache.read_text(encoding="utf-8")


def parse_nlp(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        f = line.split("|")
        if len(f) < 2 or f[0].lower() in {"token", "word"}:
            continue
        if f[0].strip():
            rows.append({"token": f[0].strip() + (f[4].strip() if len(f) > 4 else ""),
                         "speaker": f[1].strip()})
    if not rows:
        raise ValueError("no tokens")
    return rows


def parse_rttm(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            rows.append({"start": float(f[3]), "end": float(f[3]) + float(f[4]), "speaker": f[7]})
    return rows


def runs(items: list[dict]) -> list[list[dict]]:
    out: list[list[dict]] = []
    for item in items:
        if not out or out[-1][-1]["speaker"] != item["speaker"]:
            out.append([])
        out[-1].append(item)
    return out


def norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def load_vocab(path: Path) -> set[str]:
    return {norm(l) for l in path.read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")}


def turns_for_call(call_id: str, cache: Path, vocab: set[str]) -> list[dict] | None:
    tokens = parse_nlp(fetch(f"{RAW}/transcripts/nlp_references/{call_id}.nlp", cache / f"{call_id}.nlp"))
    segments = parse_rttm(fetch(f"{RAW}/rttms/{call_id}.rttm", cache / f"{call_id}.rttm"))
    t_runs, s_runs = runs(tokens), runs(segments)
    if [r[0]["speaker"] for r in t_runs] != [r[0]["speaker"] for r in s_runs]:
        return None
    out = []
    for words, segs in zip(t_runs, s_runs):
        start, end = segs[0]["start"], segs[-1]["end"]
        sentence = " ".join(w["token"] for w in words)
        n = norm(sentence)
        terms = sorted(t for t in vocab if re.search(rf"\b{re.escape(t)}\b", n))
        if MIN_TURN_S <= end - start <= MAX_TURN_S and len(n.split()) >= MIN_WORDS:
            out.append({"call_id": call_id, "speaker": words[0]["speaker"],
                        "source_start_seconds": round(start, 3), "source_end_seconds": round(end, 3),
                        "duration_seconds": round(end - start, 3), "sentence": sentence,
                        "n_words": len(n.split()), "matched_domain_terms": terms,
                        "is_domain": bool(terms)})
    return out


def assign_calls(per_call_short: dict[str, int], seed: int) -> dict[str, str]:
    """Deterministic rule, fixed before any model is run:
    shuffle aligned calls with the seed; fill the train pool until it holds at
    least TRAIN_POOL_MIN_SHORT_CLIPS clips of <=30 s; the next N_DEV_CALLS calls
    are dev; every remaining call is test."""
    calls = sorted(per_call_short)
    random.Random(seed).shuffle(calls)
    assign, total = {}, 0
    for call in calls:
        if total < TRAIN_POOL_MIN_SHORT_CLIPS:
            assign[call] = "train_pool"
            total += per_call_short[call]
        elif sum(1 for v in assign.values() if v == "dev") < N_DEV_CALLS:
            assign[call] = "dev"
        else:
            assign[call] = "test"
    return assign


def cap_turns(turns: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """Keep all domain turns, then a seeded sample of the rest up to ``cap`` per call."""
    keep = []
    for call, part in turns.groupby("call_id", sort=True):
        dom = part[part.is_domain]
        rest = part[~part.is_domain]
        room = max(cap - len(dom), 0)
        pick = rest.sample(n=min(room, len(rest)), random_state=seed) if room else rest.iloc[0:0]
        keep.append(pd.concat([dom, pick]))
    return pd.concat(keep).sort_values(["call_id", "source_start_seconds"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="synth2real/data/earnings21")
    ap.add_argument("--cache-dir", default="synth2real/data/earnings21/_source_cache")
    ap.add_argument("--domain-vocab", default="synth2real/configs/financial_terms.txt")
    args = ap.parse_args()
    out, cache = Path(args.output_dir), Path(args.cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_text = fetch(f"{RAW}/earnings21-file-metadata.csv", cache / "file-metadata.csv")
    meta = {r["file_id"]: r for r in csv.DictReader(meta_text.splitlines())}
    vocab = load_vocab(Path(args.domain_vocab))

    rows, unaligned = [], []
    for call_id in sorted(meta):
        t = turns_for_call(call_id, cache, vocab)
        (unaligned.append(call_id) if t is None else rows.extend(t))
    turns = pd.DataFrame(rows)
    turns["company"] = turns.call_id.map(lambda c: meta[c]["company_name"])
    short = turns[turns.duration_seconds <= TRAIN_CLIP_MAX_S]
    per_call_short = short.groupby("call_id").size().to_dict()
    assignment = assign_calls(per_call_short, SPLIT_SEED)
    turns["partition"] = turns.call_id.map(assignment)
    unassigned = sorted(set(turns.call_id) - set(assignment))
    assert not unassigned, unassigned
    # a call with no <=30 s turn could not be counted above; it still needs a partition
    turns.to_parquet(out / "turns.parquet", index=False)

    parts = {}
    for name, part in turns.groupby("partition"):
        short_p = part[part.duration_seconds <= TRAIN_CLIP_MAX_S]
        parts[name] = {
            "calls": sorted(part.call_id.unique()), "n_calls": int(part.call_id.nunique()),
            "n_turns_5_300s": int(len(part)), "n_turns_5_30s": int(len(short_p)),
            "n_domain_turns_5_300s": int(part.is_domain.sum()),
            "n_domain_turns_5_30s": int(short_p.is_domain.sum()),
            "hours_5_300s": round(float(part.duration_seconds.sum()) / 3600, 3),
        }
    report = {
        "schema_version": 1, "generator": "synth2real/data_prep/build_turns.py",
        "sources": {"reference_repo": REF_REPO, "reference_revision": REF_REVISION,
                    "hf_dataset": HF_DATASET, "hf_revision": HF_REVISION,
                    "license": "CC BY-SA 4.0"},
        "clip_rule": {"min_turn_seconds": MIN_TURN_S, "max_turn_seconds": MAX_TURN_S,
                      "min_words": MIN_WORDS, "train_clip_max_seconds": TRAIN_CLIP_MAX_S},
        "split_rule": {"seed": SPLIT_SEED, "train_pool_min_short_clips": TRAIN_POOL_MIN_SHORT_CLIPS,
                       "n_dev_calls": N_DEV_CALLS, "per_call_eval_cap": PER_CALL_CAP,
                       "text": assign_calls.__doc__.strip()},
        "n_calls_total": len(meta), "n_calls_aligned": int(turns.call_id.nunique()),
        "unaligned_calls_excluded": unaligned,
        "partitions": parts,
        "call_to_partition": dict(sorted(assignment.items())),
        "call_to_company": {c: meta[c]["company_name"] for c in sorted(assignment)},
        "domain_vocab_sha256": hashlib.sha256(Path(args.domain_vocab).read_bytes()).hexdigest(),
        "turns_parquet_sha256": hashlib.sha256((out / "turns.parquet").read_bytes()).hexdigest(),
    }
    (out / "splits.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_calls_total", "n_calls_aligned", "partitions")}, indent=1))


if __name__ == "__main__":
    main()
