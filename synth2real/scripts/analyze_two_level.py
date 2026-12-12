"""v2 two-level bootstrap (PLAN.md section 13, 2026-12-10, v2 item 4).

Each resample draws calls with replacement; then, for each arm independently,
draws its five seeds with replacement and averages the per-clip errors over the
drawn seeds; WER is recomputed from summed errors and summed reference words.
Reported next to the call-only intervals of results/phase4/analysis.json and
results/sensitivity/ (which are not replaced). Holm family, levels, M and the
bootstrap seed are those of PLAN.md section 7 and the 2026-12-09 entries.
Usage: analyze_two_level.py [--input results/v2_bootstrap/per_seed_errors.json] [--out DIR]
"""
import argparse, json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--input", default=str(R / "results/v2_bootstrap/per_seed_errors.json"))
ap.add_argument("--out", default=str(R / "results/v2_bootstrap"))
ap.add_argument("--drop-flagged-from", default=None,
                help="POST HOC sensitivity: directory of per-seed prediction files; every clip whose hypothesis has more than "
                     "1.6x the reference words in ANY system or seed is dropped from ALL arms before the analysis")
a = ap.parse_args()
d = json.loads(Path(a.input).read_text())
dropped = []
if a.drop_flagged_from:
    import sys
    sys.path.insert(0, str(R.parent))
    from synth2real.slice_eval.wer import TRANSFORM
    ids = d["ids"]; rw = np.array(d["ref_words"], float); bad = np.zeros(len(ids), bool)
    for f in sorted(Path(a.drop_flagged_from).glob("*__seed*.json")):
        pr = json.loads(f.read_text())["predictions"]
        bad |= np.array([len(TRANSFORM(pr[i])[0]) > 1.6 * w for i, w in zip(ids, rw)])
    dropped = [i for i, b in zip(ids, bad) if b]
    keep = ~bad
    for k in ("ids", "call_id", "is_domain", "ref_words"):
        d[k] = [x for x, kk in zip(d[k], keep) if kk]
    d["systems"] = {n: {s: [x for x, kk in zip(v, keep) if kk] for s, v in sd.items()} for n, sd in d["systems"].items()}
RES, SEED, M_PP = 10_000, 20261209, 1.0
words = np.array(d["ref_words"], float); dom = np.array(d["is_domain"], bool)
calls = sorted(set(d["call_id"])); cidx = np.array([calls.index(c) for c in d["call_id"]]); K = len(calls)
S = {n: {s: np.array(v, float) for s, v in sd.items()} for n, sd in d["systems"].items()}


def percall(x, mask):
    out = np.zeros(K); np.add.at(out, cidx, np.where(mask, x, 0.0)); return out


def sums(name, mask):
    seeds = sorted(S[name]); return np.stack([percall(S[name][s], mask) for s in seeds]), len(seeds)


def draws(rng, k):
    return rng.multinomial(k, np.full(k, 1.0 / k), size=RES)  # counts per call or per seed


def contrast(x, y, mask=None, ci=0.95, two_level=True, seed=SEED):
    mask = np.ones(len(words), bool) if mask is None else mask
    Sx, kx = sums(x, mask); Sy, ky = sums(y, mask); w = percall(words, mask)
    rng = np.random.default_rng(seed)
    cc = draws(rng, K)
    if two_level:
        wx = draws(rng, kx) / kx; wy = draws(rng, ky) / ky
    else:
        wx = np.full((RES, kx), 1.0 / kx); wy = np.full((RES, ky), 1.0 / ky)
    num = cc * (wx @ Sx - wy @ Sy)          # (RES, K)
    den = cc @ w
    b = num.sum(1) / den
    pt = (Sx.mean(0) - Sy.mean(0)).sum() / w.sum()
    lo, hi = np.quantile(b, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    p = float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))
    return dict(estimate_pp=100 * pt, ci_pp=[100 * lo, 100 * hi], p=p)


def holm(tests, two_level):
    base = {n: contrast(x, y, two_level=two_level) for n, (x, y) in tests.items()}
    order = sorted(base, key=lambda n: (base[n]["p"], -abs(base[n]["estimate_pp"]))); m = len(order); res = {}
    failed = False
    for rank, n in enumerate(order):
        k = m - rank; adj = contrast(*tests[n], ci=1 - 0.05 / k, two_level=two_level)
        ok = adj["ci_pp"][1] < 0 and not failed; failed = failed or not ok
        res[n] = dict(estimate_pp=base[n]["estimate_pp"], ci95_pp=base[n]["ci_pp"], p=base[n]["p"], holm_k=k,
                      adj_ci_pp=adj["ci_pp"], holm_significant_negative=bool(ok))
    return res


primary = {"H1": ("B100", "B10"), "H2": ("D", "C2"), "H3": ("E", "E0"),
           "H4_N10": ("F10", "B10"), "H4_N25": ("F25", "B25"), "H4_N50": ("F50", "B50")}
sens = {f"Fm_N{n}": (f"Fm{n}", f"B{n}") for n in (10, 25, 50) if len(S.get(f"Fm{n}", {})) == 5}
out = {"resamples": RES, "bootstrap_seed": SEED, "M_pp": M_PP, "primary": {}, "sensitivity": {},
       "dropped_clips": dropped, "n_clips_analysed": len(d["ids"])}
vsA = {}
for n in ("B10", "B25", "B50", "B100"):
    if n in S and "A" in S:
        vsA[f"{n}_vs_A"] = {lab: contrast(n, "A", two_level=tl) for lab, tl in (("two_level", True), ("calls_only_same_script", False))}
out["vs_A_descriptive_95"] = vsA
for lab, tl in (("two_level", True), ("calls_only_same_script", False)):
    out["primary"][lab] = holm(primary, tl); out["sensitivity"][lab] = holm(sens, tl) if sens else {}
for lab, tl in (("two_level", True), ("calls_only_same_script", False)):
    for fam, tests, pre in (("primary", primary, "H4_N"), ("sensitivity", sens, "Fm_N")):
        for n, (x, y) in tests.items():
            if n.startswith(pre):
                c = contrast(x, y, mask=~dom, two_level=tl)
                out[fam][lab][n].update(common_ci95_pp=c["ci_pp"], common_noninferior=bool(c["ci_pp"][1] <= M_PP))
Path(a.out).mkdir(parents=True, exist_ok=True)
(Path(a.out) / "analysis_two_level.json").write_text(json.dumps(out, indent=2))
lines = ["# Two-level bootstrap (calls and seeds) next to call-only intervals", "",
         "Generated by scripts/analyze_two_level.py. Paired, 10,000 resamples. `holm-adj CI` is at level 1-0.05/k.", ""]
for fam in ("primary", "sensitivity"):
    if not out[fam]["two_level"]: continue
    lines += [f"## {fam}", "", "| test | est pp | call-only 95% CI | two-level 95% CI | call-only holm-adj CI | two-level holm-adj CI | two-level Holm sig (negative) | common-speech upper (two-level) |", "|---|---:|---|---|---|---|---|---:|"]
    for n in out[fam]["two_level"]:
        t, c = out[fam]["two_level"][n], out[fam]["calls_only_same_script"][n]
        f = lambda v: f"[{v[0]:+.2f}, {v[1]:+.2f}]"
        cs = f"{t['common_ci95_pp'][1]:+.2f}" if "common_ci95_pp" in t else ""
        lines.append(f"| {n} | {t['estimate_pp']:+.2f} | {f(c['ci95_pp'])} | {f(t['ci95_pp'])} | {f(c['adj_ci_pp'])} | {f(t['adj_ci_pp'])} | {t['holm_significant_negative']} | {cs} |")
    lines.append("")
if vsA:
    lines += ["## each B arm against frozen A (descriptive, unadjusted 95%)", "", "| contrast | est pp | call-only 95% CI | two-level 95% CI |", "|---|---:|---|---|"]
    for n, v in vsA.items():
        f = lambda c: f"[{c['ci_pp'][0]:+.2f}, {c['ci_pp'][1]:+.2f}]"
        lines.append(f"| {n} | {v['two_level']['estimate_pp']:+.2f} | {f(v['calls_only_same_script'])} | {f(v['two_level'])} |")
    lines.append("")
if dropped:
    lines = [f"POST HOC SENSITIVITY: {len(dropped)} clips flagged above 1.6x reference length in any system or seed were dropped from all arms; {len(d['ids'])} clips analysed.", ""] + lines
(Path(a.out) / "analysis_two_level.md").write_text("\n".join(lines))
print("\n".join(lines))
