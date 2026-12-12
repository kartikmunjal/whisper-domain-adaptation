"""Earnings-22 B-only replication analysis (PLAN.md section 13, amendment of 2026-12-11 "Earnings-22 B-only").
Written and committed BEFORE any Earnings-22 training or result exists. Everything below is fixed now.

  E22-H1   B(100) minus B(10), overall WER. A single test, so no family correction (Holm with k = 1: the 95% interval).
           Supported if the call-only 95% paired interval (calls resampled, 10,000 resamples, seed 20261209) has an upper
           bound below zero AND the seed-mean WER falls at every step 10 -> 25 -> 50 -> 100. The two-level interval (calls,
           then each arm's five seeds) is reported next to it and does not replace it.
  descriptive  each B arm minus frozen A, call-only and two-level 95% intervals (unadjusted, no decision rule); B(100) minus A
           is the flatness check used on Earnings-21. Domain-turn WER (is_domain clips, low-n flag below 20 clips).
  sensitivity  E22-H1 and the B-vs-A contrasts recomputed without call 4461799.
  flags    clips whose hypothesis has more than 1.6x the reference words, counted per system (sum over seeds).
  post hoc drop-flagged sensitivity (NOT preregistered, labelled as such): every clip flagged in ANY system or seed is dropped
           from ALL arms and E22-H1 and the B-vs-A contrasts are recomputed.
Arms C2, D, E, F and F_m do not exist on Earnings-22 (D matching check failed twice, PLAN.md section 13).
Method is that of scripts/analyze_two_level.py. `--selftest` reproduces its Earnings-21 numbers (H1, H2 and the drop-flagged H1)
with this code.
Usage: analyze_earnings22.py [--redecode-dir DIR] [--out DIR] | --selftest
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; R = ROOT / "synth2real"
sys.path.insert(0, str(ROOT))
RES, SEED, EXCLUDED_CALL, MIN_CLIPS = 10_000, 20261209, "4461799", 20
NS = (10, 25, 50, 100)


class Data:
    def __init__(self, d, drop_calls=(), drop_ids=()):
        keep = np.array([c not in drop_calls and i not in drop_ids for c, i in zip(d["call_id"], d["ids"])])
        sel = lambda v: [x for x, k in zip(v, keep) if k]
        self.ids = sel(d["ids"]); self.words = np.array(sel(d["ref_words"]), float); self.dom = np.array(sel(d["is_domain"]), bool)
        calls = sorted(set(sel(d["call_id"]))); self.K = len(calls)
        self.cidx = np.array([calls.index(c) for c in sel(d["call_id"])])
        self.S = {n: {s: np.array(sel(v), float) for s, v in sd.items()} for n, sd in d["systems"].items()}

    def percall(self, x, mask):
        out = np.zeros(self.K); np.add.at(out, self.cidx, np.where(mask, x, 0.0)); return out

    def sums(self, name, mask):
        seeds = sorted(self.S[name]); return np.stack([self.percall(self.S[name][s], mask) for s in seeds]), len(seeds)

    def wer_by_seed(self, name, mask=None):
        mask = np.ones(len(self.words), bool) if mask is None else mask
        Sx, _ = self.sums(name, mask); return 100 * Sx.sum(1) / self.percall(self.words, mask).sum()

    def contrast(self, x, y, mask=None, ci=0.95, two_level=True):
        mask = np.ones(len(self.words), bool) if mask is None else mask
        Sx, kx = self.sums(x, mask); Sy, ky = self.sums(y, mask); w = self.percall(self.words, mask)
        rng = np.random.default_rng(SEED); K = self.K
        draws = lambda k: rng.multinomial(k, np.full(k, 1.0 / k), size=RES)
        cc = draws(K)
        if two_level: wx = draws(kx) / kx; wy = draws(ky) / ky
        else: wx = np.full((RES, kx), 1.0 / kx); wy = np.full((RES, ky), 1.0 / ky)
        b = (cc * (wx @ Sx - wy @ Sy)).sum(1) / (cc @ w)
        pt = (Sx.mean(0) - Sy.mean(0)).sum() / w.sum()
        lo, hi = np.quantile(b, [(1 - ci) / 2, 1 - (1 - ci) / 2])
        return dict(estimate_pp=float(100 * pt), ci_pp=[float(100 * lo), float(100 * hi)])

    def h1(self):
        means = [float(self.wer_by_seed(f"B{n}").mean()) for n in NS]
        co, tl = self.contrast("B100", "B10", two_level=False), self.contrast("B100", "B10", two_level=True)
        mono = all(means[i] > means[i + 1] for i in range(len(means) - 1))
        return {"estimate_pp": co["estimate_pp"], "call_only_95": co["ci_pp"], "two_level_95": tl["ci_pp"], "seed_mean_wer_by_N": dict(zip(NS, means)),
                "monotone_means": bool(mono), "supported_call_only_rule": bool(co["ci_pp"][1] < 0 and mono),
                "two_level_upper_below_zero": bool(tl["ci_pp"][1] < 0)}

    def vs_A(self):
        return {f"B{n}": {lab: self.contrast(f"B{n}", "A", two_level=tl) for lab, tl in (("call_only", False), ("two_level", True))} for n in NS}


def collect(redecode_dir, manifest=None):
    from synth2real.slice_eval.manifest import read_manifest, fingerprint
    from synth2real.slice_eval.wer import clip_errors, TRANSFORM
    df = read_manifest(manifest or R / "data/earnings22/test_manifest.parquet")
    ids = df["id"].astype(str).tolist(); refs = df["sentence"].astype(str).tolist()
    d = {"ids": ids, "call_id": df["call_id"].astype(str).tolist(), "is_domain": df["is_domain"].astype(bool).tolist(),
         "manifest_fingerprint": fingerprint(df), "systems": {}}
    rw = np.array([len(TRANSFORM(t)[0]) for t in refs]); flags = {}; meta = set()
    for f in sorted(Path(redecode_dir).glob("*__seed*.json")):
        j = json.loads(f.read_text()); hyp = [j["predictions"][i] for i in ids]
        ce = clip_errors(refs, hyp); d["ref_words"] = [int(x) for x in ce.ref_words]
        d["systems"].setdefault(j["system"], {})[str(j["seed"])] = [int(x) for x in ce.errors]
        flags.setdefault(j["system"], {})[str(j["seed"])] = [bool(len(TRANSFORM(h)[0]) > 1.6 * r) for h, r in zip(hyp, rw)]
        meta.add((j.get("git_commit"), j.get("base_model_revision")))
    return d, flags, meta


def flagged_ids(d, flags):
    bad = np.zeros(len(d["ids"]), bool)
    for sd in flags.values():
        for v in sd.values(): bad |= np.array(v)
    return {i for i, b in zip(d["ids"], bad) if b}


def fmt(v): return f"[{v[0]:+.2f}, {v[1]:+.2f}]"


def selftest():
    sil = json.loads((R / "results/v2_bootstrap_sil/per_seed_errors.json").read_text())
    ref = json.loads((R / "results/v2_bootstrap_sil/analysis_two_level.json").read_text())["primary"]
    D = Data(sil); h = D.h1()
    assert abs(h["estimate_pp"] - ref["calls_only_same_script"]["H1"]["estimate_pp"]) < 1e-9
    assert np.allclose(h["call_only_95"], ref["calls_only_same_script"]["H1"]["ci95_pp"])
    assert np.allclose(h["two_level_95"], ref["two_level"]["H1"]["ci95_pp"])
    # drop-flagged mechanism against the Earnings-21 post hoc output
    d2, flags, _ = collect(R / "results/v2_redecode_sil", R / "data/earnings21/test_manifest.parquet")
    drop = flagged_ids(d2, flags); refd = json.loads((R / "results/v2_bootstrap_sil_dropflagged/analysis_two_level.json").read_text())
    assert sorted(drop) == sorted(refd["dropped_clips"]), (sorted(drop), refd["dropped_clips"])
    h2 = Data(sil, drop_ids=drop).h1()
    assert abs(h2["estimate_pp"] - refd["primary"]["calls_only_same_script"]["H1"]["estimate_pp"]) < 1e-9
    assert np.allclose(h2["call_only_95"], refd["primary"]["calls_only_same_script"]["H1"]["ci95_pp"])
    # Earnings-21 B-vs-A descriptive numbers
    va = D.vs_A(); refa = json.loads((R / "results/v2_bootstrap_sil/analysis_two_level.json").read_text())["vs_A_descriptive_95"]
    for n in ("B10", "B100"):
        assert np.allclose(va[n]["two_level"]["ci_pp"], refa[f"{n}_vs_A"]["two_level"]["ci_pp"])
    print("SELFTEST OK: H1 call-only and two-level, drop-flagged set and H1, B-vs-A two-level all match the Earnings-21 outputs", h["supported_call_only_rule"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--redecode-dir", default=str(R / "results/earnings22/redecode_sil"))
    ap.add_argument("--out", default=str(R / "results/earnings22/analysis")); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--manifest", default=None, help="test manifest of the corpus being analysed (default: Earnings-22; the exploratory step passes Earnings-21)")
    ap.add_argument("--title", default="Earnings-22 B-only replication analysis"); a = ap.parse_args()
    if a.selftest: return selftest()
    d, flags, meta = collect(a.redecode_dir, a.manifest)
    missing = [n for n in ["A"] + [f"B{n}" for n in NS] if n not in d["systems"] or (n != "A" and len(d["systems"][n]) != 5)]
    if missing: raise SystemExit(f"incomplete decodes: {missing}")
    has_call = EXCLUDED_CALL in d["call_id"]
    full = Data(d); sens = Data(d, drop_calls=(EXCLUDED_CALL,)); drop = flagged_ids(d, flags); dropped = Data(d, drop_ids=drop)
    out = {"resamples": RES, "bootstrap_seed": SEED, "n_clips": len(full.ids), "n_calls": full.K,
           "provenance": {"analysis_git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
                          "decode_records(git_commit, base_model_revision)": sorted(map(list, meta)), "manifest_fingerprint": d["manifest_fingerprint"]},
           "E22_H1": full.h1(), "vs_A_descriptive_95": full.vs_A(),
           **({"sensitivity_excluding_call_4461799": {"n_calls": sens.K, "E22_H1": sens.h1(), "vs_A_descriptive_95": sens.vs_A()}} if has_call else {}),
           "post_hoc_drop_flagged": {"label": "post hoc, not preregistered", "dropped_clips": sorted(drop), "n_clips": len(dropped.ids),
                                      "E22_H1": dropped.h1(), "vs_A_descriptive_95": dropped.vs_A()}}
    allm = np.ones(len(full.words), bool); out["system_wer_pct"] = {}
    for n in sorted(full.S):
        w = full.wer_by_seed(n); wd = full.wer_by_seed(n, full.dom)
        out["system_wer_pct"][n] = {"overall_mean": float(w.mean()), "overall_range": [float(w.min()), float(w.max())],
                                    "domain_turn_mean_descriptive": float(wd.mean()), "n_domain_clips": int(full.dom.sum()),
                                    "domain_low_n_flag": bool(full.dom.sum() < MIN_CLIPS), "flagged_clips_1.6x_sum": int(sum(sum(v) for v in flags[n].values()))}
    Path(a.out).mkdir(parents=True, exist_ok=True); (Path(a.out) / "analysis_earnings22.json").write_text(json.dumps(out, indent=2))

    def h1_lines(title, r):
        return [f"### {title}", "", f"B(100) minus B(10): {r['estimate_pp']:+.2f} pp. Call-only 95% {fmt(r['call_only_95'])}; two-level 95% {fmt(r['two_level_95'])}. "
                f"Seed-mean WER by N: " + ", ".join(f"{k}: {v:.2f}" for k, v in r["seed_mean_wer_by_N"].items()) +
                f". Monotone: {r['monotone_means']}. **Supported under the call-only rule: {r['supported_call_only_rule']}**; two-level upper bound below zero: {r['two_level_upper_below_zero']}.", ""]

    def vs_lines(title, v):
        L = [f"### {title}", "", "| arm | est pp | call-only 95% CI | two-level 95% CI |", "|---|---:|---|---|"]
        return L + [f"| {n}_vs_A | {x['two_level']['estimate_pp']:+.2f} | {fmt(x['call_only']['ci_pp'])} | {fmt(x['two_level']['ci_pp'])} |" for n, x in v.items()] + [""]
    L = [f"# {a.title}", "", f"Generated by scripts/analyze_earnings22.py. {out['n_clips']} test clips, {out['n_calls']} calls. The call-only interval is the preregistered rule; two-level is reported next to it.", "", "## E22-H1 (preregistered, single test)", ""]
    L += h1_lines("all test calls", out["E22_H1"]) + vs_lines("each B arm against frozen A (descriptive, unadjusted 95%)", out["vs_A_descriptive_95"])
    if has_call:
        L += [f"## sensitivity: call {EXCLUDED_CALL} removed ({sens.K} calls)", ""] + h1_lines("E22-H1", out["sensitivity_excluding_call_4461799"]["E22_H1"]) + vs_lines("B vs A", out["sensitivity_excluding_call_4461799"]["vs_A_descriptive_95"])
    p = out["post_hoc_drop_flagged"]
    L += [f"## POST HOC (not preregistered): {len(drop)} flagged clips dropped from all arms ({p['n_clips']} clips analysed)", ""] + h1_lines("E22-H1", p["E22_H1"]) + vs_lines("B vs A", p["vs_A_descriptive_95"])
    L += ["## system WER and flags (descriptive; domain-turn WER has a low-n flag below 20 clips)", "", "| system | overall WER % | seed range | domain-turn WER % | clips flagged above 1.6x (sum over seeds) |", "|---|---:|---|---:|---:|"]
    for n, v in out["system_wer_pct"].items():
        L.append(f"| {n} | {v['overall_mean']:.2f} | {v['overall_range'][0]:.2f}-{v['overall_range'][1]:.2f} | {v['domain_turn_mean_descriptive']:.2f}{' (low n)' if v['domain_low_n_flag'] else ''} | {v['flagged_clips_1.6x_sum']} |")
    (Path(a.out) / "analysis_earnings22.md").write_text("\n".join(L)); print("\n".join(L))


if __name__ == "__main__":
    main()
