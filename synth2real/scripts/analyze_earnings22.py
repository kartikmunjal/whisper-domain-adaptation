"""Earnings-22 replication analysis, written and committed BEFORE any Earnings-22 result exists (owner decision 7, 2026-12-11).

Fixed here, not after seeing results:
  family    Holm step-down over four tests: H2rep = D minus C2; H4m(N) = F_m(N) minus B(N), N = 10, 25, 50. alpha 0.05.
  decision  call-clustered paired bootstrap (calls resampled), 10,000 resamples, seed 20261209; the call-only Holm-adjusted
            interval (level 1 - 0.05/k) is the preregistered rule. The two-level interval (calls, then each arm's five
            seeds) is reported next to it and does not replace it.
  H2rep     supported if the adjusted interval for D minus C2 excludes zero on the negative side.
  H4m(N)    supported at N if the adjusted interval for F_m(N) minus B(N) excludes zero on the negative side AND the
            common-speech (non-domain clips) 95% paired interval has upper bound <= M = 1.0 pp. Overall: every N.
  sensitivity  same family recomputed with call 4461799 removed (PLAN.md section 13, 2026-12-11 corrections).
  descriptive  every system against frozen A (unadjusted 95%); domain-turn WER (is_domain clips; low-n flag below 20 clips);
            1.6x reference-length flag counts per system. None of these enters a decision rule.
Method is that of scripts/analyze_two_level.py; `--selftest` reproduces its Earnings-21 H2 numbers from the same code path.
Usage: analyze_earnings22.py [--redecode-dir DIR] [--out DIR] | --selftest
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; R = ROOT / "synth2real"
sys.path.insert(0, str(ROOT))
RES, SEED, M_PP, EXCLUDED_CALL, MIN_CLIPS = 10_000, 20261209, 1.0, "4461799", 20
NS = (10, 25, 50)


class Data:
    def __init__(self, d, drop_calls=()):
        keep = np.array([c not in drop_calls for c in d["call_id"]])
        sel = lambda v: [x for x, k in zip(v, keep) if k]
        self.ids = sel(d["ids"]); self.words = np.array(sel(d["ref_words"]), float); self.dom = np.array(sel(d["is_domain"]), bool)
        calls = sorted(set(sel(d["call_id"]))); self.K = len(calls)
        self.cidx = np.array([calls.index(c) for c in sel(d["call_id"])])
        self.S = {n: {s: np.array(sel(v), float) for s, v in sd.items()} for n, sd in d["systems"].items()}

    def percall(self, x, mask):
        out = np.zeros(self.K); np.add.at(out, self.cidx, np.where(mask, x, 0.0)); return out

    def sums(self, name, mask):
        seeds = sorted(self.S[name]); return np.stack([self.percall(self.S[name][s], mask) for s in seeds]), len(seeds)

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
        return dict(estimate_pp=100 * pt, ci_pp=[100 * lo, 100 * hi], p=float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))))

    def holm(self, tests, two_level):
        base = {n: self.contrast(*xy, two_level=two_level) for n, xy in tests.items()}
        order = sorted(base, key=lambda n: (base[n]["p"], -abs(base[n]["estimate_pp"]))); m = len(order); res = {}; failed = False
        for rank, n in enumerate(order):
            k = m - rank; adj = self.contrast(*tests[n], ci=1 - 0.05 / k, two_level=two_level)
            ok = adj["ci_pp"][1] < 0 and not failed; failed = failed or not ok
            res[n] = dict(estimate_pp=base[n]["estimate_pp"], ci95_pp=base[n]["ci_pp"], p=base[n]["p"], holm_k=k,
                          adj_ci_pp=adj["ci_pp"], adj_excludes_zero_negative=bool(ok))
        return res

    def family(self):
        tests = {"H2rep": ("D", "C2"), **{f"H4m_N{n}": (f"Fm{n}", f"B{n}") for n in NS}}
        out = {lab: self.holm(tests, tl) for lab, tl in (("call_only", False), ("two_level", True))}
        for lab, tl in (("call_only", False), ("two_level", True)):
            for n in NS:
                c = self.contrast(f"Fm{n}", f"B{n}", mask=~self.dom, two_level=tl)
                r = out[lab][f"H4m_N{n}"]; r["common_ci95_pp"] = c["ci_pp"]; r["common_noninferior"] = bool(c["ci_pp"][1] <= M_PP)
                r["H4_supported_at_N"] = bool(r["adj_excludes_zero_negative"] and r["common_noninferior"])
            out[lab]["H2rep"]["H2_supported"] = out[lab]["H2rep"]["adj_excludes_zero_negative"]
            out[lab]["H4_supported_overall"] = all(out[lab][f"H4m_N{n}"]["H4_supported_at_N"] for n in NS)
        return out


def collect(redecode_dir):
    import pandas as pd
    from synth2real.slice_eval.manifest import read_manifest, fingerprint
    from synth2real.slice_eval.wer import clip_errors, TRANSFORM
    df = read_manifest(R / "data/earnings22/test_manifest.parquet")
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


def fmt(v): return f"[{v[0]:+.2f}, {v[1]:+.2f}]"


def table(res):
    L = ["| test | est pp | call-only 95% CI | two-level 95% CI | call-only Holm-adj CI | two-level Holm-adj CI | common-speech upper (call-only) | rule met (call-only) |", "|---|---:|---|---|---|---|---:|---|"]
    for n, c in res["call_only"].items():
        if not isinstance(c, dict): continue
        t = res["two_level"][n]
        cs = f"{c['common_ci95_pp'][1]:+.2f}" if "common_ci95_pp" in c else ""
        met = c.get("H4_supported_at_N", c.get("H2_supported"))
        L.append(f"| {n} | {c['estimate_pp']:+.2f} | {fmt(c['ci95_pp'])} | {fmt(t['ci95_pp'])} | {fmt(c['adj_ci_pp'])} | {fmt(t['adj_ci_pp'])} | {cs} | {met} |")
    return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--redecode-dir", default=str(R / "results/earnings22/redecode_sil"))
    ap.add_argument("--out", default=str(R / "results/earnings22/analysis")); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    if a.selftest:
        d = json.loads((R / "results/v2_bootstrap_sil/per_seed_errors.json").read_text()); D = Data(d)
        got = D.contrast("D", "C2", two_level=False); ref = json.loads((R / "results/v2_bootstrap_sil/analysis_two_level.json").read_text())["primary"]["calls_only_same_script"]["H2"]
        assert abs(got["estimate_pp"] - ref["estimate_pp"]) < 1e-9 and np.allclose(got["ci_pp"], ref["ci95_pp"]), (got, ref)
        h = D.holm({"H2": ("D", "C2"), "H1": ("B100", "B10")}, False)
        print("SELFTEST OK", got); return
    d, flags, meta = collect(a.redecode_dir)
    need = ["A", "C2", "D"] + [f"{p}{n}" for p in ("B", "Fm") for n in NS]
    missing = [n for n in need if n not in d["systems"] or (n != "A" and len(d["systems"][n]) != 5)]
    if missing: raise SystemExit(f"incomplete decodes: {missing}")
    full = Data(d); sens = Data(d, drop_calls=(EXCLUDED_CALL,))
    out = {"resamples": RES, "bootstrap_seed": SEED, "M_pp": M_PP, "n_clips": len(full.ids), "n_calls": full.K,
           "provenance": {"analysis_git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
                          "decode_records(git_commit, base_model_revision)": sorted(map(list, meta)), "manifest_fingerprint": d["manifest_fingerprint"]},
           "primary": full.family(), "sensitivity_excluding_call_4461799": {"n_calls": sens.K, **sens.family()}}
    allm = np.ones(len(full.words), bool); vsA = {}
    for n in sorted(full.S):
        if n == "A": continue
        vsA[n] = {lab: full.contrast(n, "A", two_level=tl) for lab, tl in (("call_only", False), ("two_level", True))}
    out["vs_A_descriptive_95"] = vsA
    out["system_wer_pct"] = {}
    for n in sorted(full.S):
        w = [100 * full.sums(n, allm)[0][i].sum() / full.percall(full.words, allm).sum() for i in range(len(full.S[n]))]
        wd = [100 * full.sums(n, full.dom)[0][i].sum() / full.percall(full.words, full.dom).sum() for i in range(len(full.S[n]))]
        out["system_wer_pct"][n] = {"overall_mean": float(np.mean(w)), "overall_range": [min(w), max(w)],
                                    "domain_turn_mean_descriptive": float(np.mean(wd)), "n_domain_clips": int(full.dom.sum()),
                                    "domain_low_n_flag": bool(full.dom.sum() < MIN_CLIPS),
                                    "flagged_clips_1.6x_sum": int(sum(sum(v) for v in flags[n].values()))}
    Path(a.out).mkdir(parents=True, exist_ok=True); (Path(a.out) / "analysis_earnings22.json").write_text(json.dumps(out, indent=2))
    L = ["# Earnings-22 replication analysis", "", f"Generated by scripts/analyze_earnings22.py. {out['n_clips']} test clips, {out['n_calls']} calls, 10,000 resamples. The call-only Holm-adjusted interval is the preregistered rule; two-level is reported next to it.", "", "## primary (all test calls)", ""]
    L += table(out["primary"]); L += ["", f"H4 supported overall (call-only rule): {out['primary']['call_only']['H4_supported_overall']}; two-level: {out['primary']['two_level']['H4_supported_overall']}", ""]
    L += [f"## sensitivity: call {EXCLUDED_CALL} removed ({sens.K} calls)", ""] + table(out["sensitivity_excluding_call_4461799"])
    L += ["", "## system WER (descriptive; domain-turn WER has a low-n flag below 20 clips)", "", "| system | overall WER % | seed range | domain-turn WER % | flagged clips (1.6x) |", "|---|---:|---|---:|---:|"]
    for n, v in out["system_wer_pct"].items():
        L.append(f"| {n} | {v['overall_mean']:.2f} | {v['overall_range'][0]:.2f}-{v['overall_range'][1]:.2f} | {v['domain_turn_mean_descriptive']:.2f}{' (low n)' if v['domain_low_n_flag'] else ''} | {v['flagged_clips_1.6x_sum']} |")
    L += ["", "## each system against frozen A (descriptive, unadjusted 95%)", "", "| system | est pp | call-only 95% CI | two-level 95% CI |", "|---|---:|---|---|"]
    for n, v in vsA.items(): L.append(f"| {n} | {v['two_level']['estimate_pp']:+.2f} | {fmt(v['call_only']['ci_pp'])} | {fmt(v['two_level']['ci_pp'])} |")
    (Path(a.out) / "analysis_earnings22.md").write_text("\n".join(L)); print("\n".join(L))


if __name__ == "__main__":
    main()
