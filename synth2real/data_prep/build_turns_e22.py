#!/usr/bin/env python3
"""Earnings-22 turn table and ticker-grouped split (text only, no audio, no model).

PLAN.md section 13, v2 item 7 and PLAN_EARNINGS22_DRAFT.md. Source: Rev speech-datasets at the same pinned
revision as Earnings-21 (earnings22/transcripts/force_aligned_nlp_references). A call is usable when its
force-aligned reference has token timestamp coverage >= 0.95, non-monotone start fraction <= 0.005 and last
timestamp at most 5.0 s past the file length (the criteria of data_prep/scope_earnings22.py). A turn is a
maximal same-speaker token run; its start is the first timed token's start and its end the last timed
token's end. Turn rules are those of Earnings-21 (5 to 300 s, at least 8 words; training clips at most 30 s).
Partitions group calls by ticker (company) so no company is on both sides; seed 20261211; train pool fills
until it holds at least 200 turns of 30 s or less, the next 4 calls are dev, the rest are test.
"""
import argparse, hashlib, json, random, re, sys, urllib.parse
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_turns import MIN_TURN_S, MAX_TURN_S, MIN_WORDS, TRAIN_CLIP_MAX_S, TRAIN_POOL_MIN_SHORT_CLIPS, N_DEV_CALLS, PER_CALL_CAP, norm, runs, load_vocab
from scope_earnings22 import get, parse, RAW, API, SHA, MIN_TS_COVERAGE, MAX_NONMONOTONE, MAX_OVERRUN_S

SPLIT_SEED = 20261211


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--output-dir", default="synth2real/data/earnings22")
    ap.add_argument("--vocab", default=str(HERE.parent / "configs/financial_terms.txt"))
    a = ap.parse_args(); cache = Path(a.cache); out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(get(f"{RAW}/metadata.csv", cache / "metadata.csv") and cache / "metadata.csv")
    names = [x["name"] for x in json.loads(get(API, cache / "listing.json"))]
    vocab = load_vocab(Path(a.vocab)); rows, calls = [], {}
    for n in names:
        cid = n.replace(".aligned.nlp", "")
        toks = parse(get(f"{RAW}/transcripts/force_aligned_nlp_references/{urllib.parse.quote(n)}", cache / "fa" / n))
        m = meta[meta["File ID"].astype(str) == cid]
        length = float(m["File Length (seconds)"].iloc[0]); ticker = str(m["Ticker Symbol"].iloc[0])
        timed = [t for t in toks if t["ts"] is not None and t["te"] is not None]
        cov = len(timed) / max(1, len(toks)); st = [t["ts"] for t in timed]
        nonmono = sum(1 for x, y in zip(st, st[1:]) if y < x - 1e-6) / max(1, len(st))
        over = (max(t["te"] for t in timed) - length) if timed else None
        if not (cov >= MIN_TS_COVERAGE and nonmono <= MAX_NONMONOTONE and (over is None or over <= MAX_OVERRUN_S)):
            continue
        calls[cid] = {"ticker": ticker, "ts_coverage": cov, "length_s": length}
        for r in runs(toks):
            w = [t for t in r if t["ts"] is not None and t["te"] is not None]
            if not w: continue
            s, e = w[0]["ts"], w[-1]["te"]; sent = " ".join(t["token"] for t in r); nt = norm(sent)
            if MIN_TURN_S <= e - s <= MAX_TURN_S and len(nt.split()) >= MIN_WORDS:
                terms = sorted(t for t in vocab if re.search(rf"\b{re.escape(t)}\b", nt))
                rows.append({"call_id": cid, "speaker": r[0]["speaker"], "source_start_seconds": round(s, 3),
                             "source_end_seconds": round(e, 3), "duration_seconds": round(e - s, 3), "sentence": sent,
                             "n_words": len(nt.split()), "matched_domain_terms": terms, "is_domain": bool(terms),
                             "company": calls[cid]["ticker"]})
    turns = pd.DataFrame(rows)
    short = turns[turns.duration_seconds <= TRAIN_CLIP_MAX_S].groupby("call_id").size().to_dict()
    by_t = {}
    for c, v in calls.items(): by_t.setdefault(v["ticker"], []).append(c)
    order = sorted(by_t); random.Random(SPLIT_SEED).shuffle(order)
    assign, total, ndev = {}, 0, 0
    for t in order:
        cs = by_t[t]
        if total < TRAIN_POOL_MIN_SHORT_CLIPS:
            part = "train_pool"; total += sum(short.get(c, 0) for c in cs)
        elif ndev < N_DEV_CALLS:
            part = "dev"; ndev += len(cs)
        else:
            part = "test"
        for c in cs: assign[c] = part
    turns["partition"] = turns.call_id.map(assign)
    turns.to_parquet(out / "turns.parquet", index=False)
    parts = {}
    for name, p in turns.groupby("partition"):
        sp = p[p.duration_seconds <= TRAIN_CLIP_MAX_S]
        parts[name] = {"calls": sorted(p.call_id.unique()), "n_calls": int(p.call_id.nunique()), "n_tickers": int(p.company.nunique()),
                       "n_turns_5_300s": len(p), "n_turns_5_30s": len(sp), "n_domain_turns_5_300s": int(p.is_domain.sum()),
                       "n_domain_turns_5_30s": int(sp.is_domain.sum()), "hours_5_300s": round(float(p.duration_seconds.sum()) / 3600, 3)}
    tick_parts = turns.groupby("company").partition.nunique()
    rep = {"generator": "synth2real/data_prep/build_turns_e22.py", "source_sha": SHA, "license": "CC BY-SA 4.0 (transcripts)",
           "usable_criteria": {"min_ts_coverage": MIN_TS_COVERAGE, "max_nonmonotone": MAX_NONMONOTONE, "max_overrun_s": MAX_OVERRUN_S},
           "split_rule": {"seed": SPLIT_SEED, "grouping": "ticker", "train_pool_min_short_clips": TRAIN_POOL_MIN_SHORT_CLIPS,
                          "n_dev_calls": N_DEV_CALLS, "per_call_eval_cap": PER_CALL_CAP},
           "n_usable_calls": len(calls), "tickers_in_more_than_one_partition": int((tick_parts > 1).sum()),
           "partitions": parts, "call_to_partition": dict(sorted(assign.items())),
           "call_to_ticker": {c: calls[c]["ticker"] for c in sorted(calls)}, "call_ts_coverage": {c: calls[c]["ts_coverage"] for c in sorted(calls)},
           "domain_vocab_sha256": hashlib.sha256(Path(a.vocab).read_bytes()).hexdigest(),
           "turns_parquet_sha256": hashlib.sha256((out / "turns.parquet").read_bytes()).hexdigest()}
    (out / "splits.json").write_text(json.dumps(rep, indent=1)); print(json.dumps({k: rep[k] for k in ("n_usable_calls", "tickers_in_more_than_one_partition")}))
    for k, v in parts.items(): print(k, {x: v[x] for x in v if x != "calls"})


if __name__ == "__main__":
    main()
