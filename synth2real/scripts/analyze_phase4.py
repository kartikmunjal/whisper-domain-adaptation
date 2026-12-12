"""Phase 4 analysis: Holm-corrected H1 to H4 on the sealed test partition.

Inputs: results/phase4/*.json (slice_eval reports with per-clip errors) and the
test manifest (for the common-speech mask). Outputs: results/phase4/analysis.json.
Rules are PLAN.md section 7 and the section 13 amendment of 2026-12-09; nothing
here changes them.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R.parent))
from synth2real.slice_eval.stats import _cluster_sums, _draw_counts, encode_clusters, paired_interval

D = R / "results/phase4"; M_PP = 1.0; RES = 10_000; BOOT_SEED = 20261209
man = pd.read_parquet(R / "data/earnings21/test_manifest.parquet").set_index("id")


def arrays(f):
    rep = json.loads((D / f).read_text())
    pc = pd.DataFrame(rep["per_clip"]).set_index("id")
    pc["is_domain"] = man.loc[pc.index, "is_domain"].astype(bool)
    cid, k = encode_clusters(pc["cluster"].values)
    return rep, pc, cid, k


def boot(f, mask_fn=None, ci=0.95):
    rep, pc, cid, k = arrays(f)
    mask = np.ones(len(pc), bool) if mask_fn is None else mask_fn(pc).values
    out = paired_interval(pc.model_errors.values, pc.reference_errors.values, pc.ref_words.values, cid, k, mask,
                          n_resamples=RES, seed=BOOT_SEED, ci=ci)
    # two-sided bootstrap p-value from the same draws
    words = _cluster_sums(pc.ref_words.values.astype(float), cid, k, mask)
    numer = (_cluster_sums(pc.model_errors.values.astype(float), cid, k, mask)
             - _cluster_sums(pc.reference_errors.values.astype(float), cid, k, mask))
    counts = _draw_counts(k, RES, BOOT_SEED); den = counts @ words
    b = np.where(den > 0, (counts @ numer) / den, np.nan); b = b[~np.isnan(b)]
    out["p_two_sided"] = float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))
    return out


tests = {"H1": "H1_B100_vs_B10.json", "H2": "H2_D_vs_C2.json", "H3": "H3_E_vs_E0.json",
         "H4_N10": "H4_F10_vs_B10.json", "H4_N25": "H4_F25_vs_B25.json", "H4_N50": "H4_F50_vs_B50.json"}
base = {n: boot(f) for n, f in tests.items()}
order = sorted(base, key=lambda n: (base[n]["p_two_sided"], -abs(base[n]["estimate"])))
m = len(order); res = {}
for rank, n in enumerate(order):
    k = m - rank                      # Holm multiplier: 6 for the smallest p, down to 1
    adj = boot(tests[n], ci=1 - 0.05 / k)
    res[n] = {"estimate_pp": 100 * base[n]["estimate"], "p_two_sided": base[n]["p_two_sided"], "holm_k": k,
              "adj_ci_pp": [100 * adj["ci_low"], 100 * adj["ci_high"]],
              "excludes_zero_negative": bool(adj["ci_high"] < 0), "n_clips": base[n]["n_clips"], "n_calls": base[n]["n_clusters"]}
# Holm adjusted significance is monotone: once a test fails, all later (larger p) fail.
failed = False
for n in order:
    if failed or not res[n]["excludes_zero_negative"]:
        failed = True; res[n]["holm_significant_negative"] = False
    else:
        res[n]["holm_significant_negative"] = True

# H4 common-speech non-inferiority: upper bound of the 95% paired interval, common turns only
for N in (10, 25, 50):
    c = boot(f"H4_F{N}_vs_B{N}.json", mask_fn=lambda pc: ~pc.is_domain)
    ci = res[f"H4_N{N}"]
    ci["common_speech_diff_pp"] = 100 * c["estimate"]; ci["common_speech_ci_pp"] = [100 * c["ci_low"], 100 * c["ci_high"]]
    ci["common_noninferior"] = bool(100 * c["ci_high"] <= M_PP)
    ci["H4_supported_at_N"] = bool(ci["holm_significant_negative"] and ci["common_noninferior"])

# H1 additional conditions: point estimates fall at every step; flat rule
curve = {}
for n in (10, 25, 50, 100):
    rep = json.loads((D / f"B{n}_vs_A.json").read_text()); row = next(x for x in rep["rows"] if x["slice"] == "overall")
    curve[n] = {"wer_pct": 100 * row["model"]["estimate"], "minus_A_pp": 100 * row["delta_model_minus_reference"]["estimate"],
                "minus_A_ci_pp": [100 * row["delta_model_minus_reference"]["ci_low"], 100 * row["delta_model_minus_reference"]["ci_high"]]}
mono = all(curve[a]["wer_pct"] > curve[b]["wer_pct"] for a, b in ((10, 25), (25, 50), (50, 100)))
flat = curve[100]["minus_A_ci_pp"][0] <= 0 <= curve[100]["minus_A_ci_pp"][1]
res["H1"]["monotone_decreasing"] = mono; res["H1_flat_vs_A"] = flat
res["H1"]["H1_supported"] = bool(res["H1"]["holm_significant_negative"] and mono)
res["H4_supported_overall"] = all(res[f"H4_N{N}"]["H4_supported_at_N"] for N in (10, 25, 50))
out = {"M_pp": M_PP, "holm_order": order, "tests": res, "b_curve": curve, "resamples": RES, "bootstrap_seed": BOOT_SEED}
(D / "analysis.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))
