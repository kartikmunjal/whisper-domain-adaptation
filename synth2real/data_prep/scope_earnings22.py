"""Scoping only: what Earnings-22 could support for a call-disjoint replication. No model, no audio.

Reads the pinned Rev speech-datasets revision (same commit as the Earnings-21 references) and reports,
per call, whether the force-aligned reference carries usable word timestamps, how many eligible turns
it yields under the same turn rules as Earnings-21 (5 to 300 s, at least 8 words; training clips at most
30 s), and what partitions the Earnings-21 split rule would give when calls of one company (ticker) are
kept together. The usable-call criteria below are proposals for the owner, written before the counts.
"""
import argparse, json, random, re, sys, urllib.parse, urllib.request
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_turns import MIN_TURN_S, MAX_TURN_S, MIN_WORDS, TRAIN_CLIP_MAX_S, PER_CALL_CAP, TRAIN_POOL_MIN_SHORT_CLIPS, N_DEV_CALLS, norm, runs, load_vocab

SHA = "c05ab6fd8b4b627d123c922a22a39e993dd37635"
RAW = f"https://raw.githubusercontent.com/revdotcom/speech-datasets/{SHA}/earnings22"
API = f"https://api.github.com/repos/revdotcom/speech-datasets/contents/earnings22/transcripts/force_aligned_nlp_references?ref={SHA}"
# Proposed usable-call criteria (not yet adopted):
MIN_TS_COVERAGE, MAX_NONMONOTONE, MAX_OVERRUN_S = 0.95, 0.005, 5.0


def get(url, cache):
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    return cache.read_text(encoding="utf-8")


def parse(text):
    rows = []
    for line in text.splitlines()[1:]:
        f = line.split("|")
        if len(f) < 4 or not f[0].strip():
            continue
        ts = float(f[2]) if f[2].strip() else None
        te = float(f[3]) if f[3].strip() else None
        rows.append({"token": f[0].strip() + (f[4].strip() if len(f) > 4 else ""), "speaker": f[1].strip(), "ts": ts, "te": te})
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--vocab", default=str(HERE.parent / "configs/financial_terms.txt"))
    ap.add_argument("--out", required=True); a = ap.parse_args(); cache = Path(a.cache)
    meta = pd.read_csv(get(f"{RAW}/metadata.csv", cache / "metadata.csv") and cache / "metadata.csv")
    names = [x["name"] for x in json.loads(get(API, cache / "listing.json"))]
    vocab = load_vocab(Path(a.vocab)); calls = []
    for n in names:
        cid = n.replace(".aligned.nlp", "")
        toks = parse(get(f"{RAW}/transcripts/force_aligned_nlp_references/{urllib.parse.quote(n)}", cache / "fa" / n))
        row = meta[meta["File ID"].astype(str) == cid]
        length = float(row["File Length (seconds)"].iloc[0]) if len(row) else None
        ticker = str(row["Ticker Symbol"].iloc[0]) if len(row) else None
        country = str(row["Country by Ticker"].iloc[0]) if len(row) else None
        with_ts = [t for t in toks if t["ts"] is not None and t["te"] is not None]
        coverage = len(with_ts) / max(1, len(toks))
        starts = [t["ts"] for t in with_ts]; nonmono = sum(1 for x, y in zip(starts, starts[1:]) if y < x - 1e-6) / max(1, len(starts))
        overrun = (max(t["te"] for t in with_ts) - length) if with_ts and length else None
        usable = bool(coverage >= MIN_TS_COVERAGE and nonmono <= MAX_NONMONOTONE and (overrun is None or overrun <= MAX_OVERRUN_S))
        turns = []
        for r in runs(toks):
            w = [t for t in r if t["ts"] is not None and t["te"] is not None]
            if not w:
                continue
            start, end = w[0]["ts"], w[-1]["te"]; text = " ".join(t["token"] for t in r); nt = norm(text)
            if MIN_TURN_S <= end - start <= MAX_TURN_S and len(nt.split()) >= MIN_WORDS:
                dom = any(re.search(rf"\b{re.escape(t)}\b", nt) for t in vocab)
                turns.append({"dur": end - start, "dom": dom})
        calls.append({"call_id": cid, "ticker": ticker, "country": country, "length_s": length, "tokens": len(toks), "ts_coverage": coverage,
                      "nonmonotone_fraction": nonmono, "overrun_s": overrun, "usable": usable, "eligible_turns": len(turns),
                      "short_turns": sum(1 for t in turns if t["dur"] <= TRAIN_CLIP_MAX_S), "domain_turns": sum(t["dom"] for t in turns),
                      "domain_short_turns": sum(1 for t in turns if t["dom"] and t["dur"] <= TRAIN_CLIP_MAX_S),
                      "eligible_hours": sum(t["dur"] for t in turns) / 3600})
    df = pd.DataFrame(calls); use = df[df.usable].reset_index(drop=True)
    # sensitivity of the counts to the coverage threshold (fixed grid; no threshold is selected here)
    by_thr = []
    for thr in (0.95, 0.90, 0.80, 0.70):
        u = df[(df.ts_coverage >= thr) & (df.nonmonotone_fraction <= MAX_NONMONOTONE) & (df.overrun_s.fillna(0) <= MAX_OVERRUN_S)]
        sims_t = []
        grp = {t: g for t, g in u.groupby("ticker")}
        for seed in range(1, 21):
            order = sorted(grp); random.Random(seed).shuffle(order); short = 0; nd = 0; test = []
            for t in order:
                g = grp[t]
                if short < TRAIN_POOL_MIN_SHORT_CLIPS: short += int(g.short_turns.sum())
                elif nd < N_DEV_CALLS: nd += len(g)
                else: test.append(g)
            T = pd.concat(test) if test else u.iloc[0:0]
            sims_t.append((len(T), int(T.domain_turns.sum()) if len(T) else 0))
        tc = sorted(x[0] for x in sims_t); td = sorted(x[1] for x in sims_t)
        by_thr.append({"min_ts_coverage": thr, "usable_calls": int(len(u)), "usable_tickers": int(u.ticker.nunique()), "eligible_turns": int(u.eligible_turns.sum()),
                       "short_turns": int(u.short_turns.sum()), "domain_turns": int(u.domain_turns.sum()), "test_calls_median": tc[len(tc) // 2], "test_calls_min_max": [tc[0], tc[-1]],
                       "test_domain_turns_median": td[len(td) // 2]})
    summ = {"source_sha": SHA, "n_calls": len(df), "n_tickers": int(df.ticker.nunique()), "n_countries": int(df.country.nunique()),
            "total_hours_metadata": float(df.length_s.sum() / 3600), "n_usable": int(df.usable.sum()), "n_usable_tickers": int(use.ticker.nunique()),
            "criteria": {"min_ts_coverage": MIN_TS_COVERAGE, "max_nonmonotone_fraction": MAX_NONMONOTONE, "max_overrun_s": MAX_OVERRUN_S},
            "unusable": df[~df.usable][["call_id", "ts_coverage", "nonmonotone_fraction", "overrun_s"]].to_dict("records"),
            "usable_eligible_turns": int(use.eligible_turns.sum()), "usable_short_turns": int(use.short_turns.sum()),
            "usable_domain_turns": int(use.domain_turns.sum()), "usable_domain_short_turns": int(use.domain_short_turns.sum()),
            "usable_eligible_hours": float(use.eligible_hours.sum()), "by_coverage_threshold": by_thr}
    # illustrative partitions under the Earnings-21 rule, with calls of one ticker kept together; seeds are not the real seed
    sims = []
    groups = {t: g.reset_index(drop=True) for t, g in use.groupby("ticker")}
    for seed in range(1, 21):
        order = sorted(groups); random.Random(seed).shuffle(order)
        pool, dev, test = [], [], []; short = 0
        for t in order:
            g = groups[t]
            if short < TRAIN_POOL_MIN_SHORT_CLIPS:
                pool.append(g); short += int(g.short_turns.sum())
            elif sum(len(x) for x in dev) < N_DEV_CALLS:
                dev.append(g)
            else:
                test.append(g)
        T = pd.concat(test) if test else use.iloc[0:0]
        cap = int(sum(min(PER_CALL_CAP, r.eligible_turns) if r.domain_turns == 0 else min(max(PER_CALL_CAP, r.domain_turns), r.eligible_turns) for r in T.itertuples()))
        sims.append({"seed": seed, "train_calls": int(sum(len(x) for x in pool)), "dev_calls": int(sum(len(x) for x in dev)), "test_calls": int(len(T)),
                     "test_tickers": int(T.ticker.nunique()) if len(T) else 0, "test_eval_turns_capped": cap, "test_domain_turns": int(T.domain_turns.sum()) if len(T) else 0})
    S = pd.DataFrame(sims); summ["illustrative_partitions"] = {"rule": "Earnings-21 rule with ticker groups kept together (seeds 1..20, not the real seed)",
        "test_calls_min_median_max": [int(S.test_calls.min()), float(S.test_calls.median()), int(S.test_calls.max())],
        "test_eval_turns_min_median_max": [int(S.test_eval_turns_capped.min()), float(S.test_eval_turns_capped.median()), int(S.test_eval_turns_capped.max())],
        "test_domain_turns_min_median_max": [int(S.test_domain_turns.min()), float(S.test_domain_turns.median()), int(S.test_domain_turns.max())],
        "train_calls_min_median_max": [int(S.train_calls.min()), float(S.train_calls.median()), int(S.train_calls.max())]}
    Path(a.out).write_text(json.dumps({"summary": summ, "calls": calls}, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
