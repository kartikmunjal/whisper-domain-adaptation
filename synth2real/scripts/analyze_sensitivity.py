"""H4 sensitivity analysis: F_m(N) minus B(N). Specified in PLAN.md section 13 (2026-12-10).
Not confirmatory; separate Holm family of three; does not touch the primary analysis."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R.parent))
from synth2real.slice_eval.stats import _cluster_sums, _draw_counts, encode_clusters, paired_interval
D = R / "results/sensitivity"; RES = 10_000; SEED = 20261209; M_PP = 1.0
man = pd.read_parquet(R / "data/earnings21/test_manifest.parquet").set_index("id")


def boot(f, common=False, ci=0.95):
    rep = json.loads((D / f).read_text()); pc = pd.DataFrame(rep["per_clip"]).set_index("id")
    dom = man.loc[pc.index, "is_domain"].astype(bool).values
    cid, k = encode_clusters(pc["cluster"].values); mask = ~dom if common else np.ones(len(pc), bool)
    out = paired_interval(pc.model_errors.values, pc.reference_errors.values, pc.ref_words.values, cid, k, mask,
                          n_resamples=RES, seed=SEED, ci=ci)
    w = _cluster_sums(pc.ref_words.values.astype(float), cid, k, mask)
    nu = (_cluster_sums(pc.model_errors.values.astype(float), cid, k, mask) - _cluster_sums(pc.reference_errors.values.astype(float), cid, k, mask))
    c = _draw_counts(k, RES, SEED); den = c @ w; b = np.where(den > 0, (c @ nu) / den, np.nan); b = b[~np.isnan(b)]
    out["p_two_sided"] = float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))); return out


res = {}
base = {n: boot(f"SENS_Fm{n}_vs_B{n}.json") for n in (10, 25, 50)}
order = sorted(base, key=lambda n: (base[n]["p_two_sided"], -abs(base[n]["estimate"])))
failed = False
for rank, n in enumerate(order):
    k = len(order) - rank; adj = boot(f"SENS_Fm{n}_vs_B{n}.json", ci=1 - 0.05 / k); com = boot(f"SENS_Fm{n}_vs_B{n}.json", common=True)
    vsF = boot(f"SENS_Fm{n}_vs_F{n}.json")
    sig = (not failed) and adj["ci_high"] < 0; failed = failed or not sig
    res[f"N{n}"] = {"Fm_minus_B_pp": 100 * base[n]["estimate"], "unadjusted_95_ci_pp": [100 * base[n]["ci_low"], 100 * base[n]["ci_high"]],
                    "p_two_sided": base[n]["p_two_sided"], "holm_k": k, "holm_adjusted_ci_pp": [100 * adj["ci_low"], 100 * adj["ci_high"]],
                    "holm_significant_negative": bool(sig),
                    "common_speech_diff_pp": 100 * com["estimate"], "common_speech_ci_pp": [100 * com["ci_low"], 100 * com["ci_high"]],
                    "common_noninferior": bool(100 * com["ci_high"] <= M_PP),
                    "Fm_minus_F_pp": 100 * vsF["estimate"], "Fm_minus_F_ci_pp": [100 * vsF["ci_low"], 100 * vsF["ci_high"]]}
out = {"label": "sensitivity analysis, not confirmatory", "M_pp": M_PP, "holm_order": order, "tests": res}
(D / "analysis.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))
