"""Regenerate the H4 sensitivity block of RESULTS.md from results/sensitivity/analysis.json."""
import json, re
from pathlib import Path
R = Path(__file__).resolve().parents[1]
A = json.loads((R / "results/sensitivity/analysis.json").read_text()); T = A["tests"]
pp = lambda v: f"{v:+.2f}"
L = ["<!-- BEGIN SENSITIVITY -->", "",
     "### H4 sensitivity analysis: F with real exposure matched to B (not confirmatory)", "",
     "Specified in `PLAN.md` section 13 (entry of 2026-12-10) before any run, after the test partition had been opened and analysed. It does not enter the Holm family of the primary tests, it does not change the primary table or the headline, and a result in either direction would not turn H4 into a supported hypothesis. Arm F_m(N): the same N real clips and the same synthetic corpus as F(N), 200 optimizer steps at effective batch 8, 50% real and 50% synthetic examples, so real exposure (800 examples) equals B(N) at 100 steps. Known confounds: total steps and synthetic exposure both double relative to F; the dev calibration found B at 200 steps worse than at 100 for N=50. Source: `results/sensitivity/analysis.json` (`scripts/analyze_sensitivity.py`).", "",
     "| N | F_m minus B, overall, pp | Unadjusted 95% interval | Holm k (3-test family) | Holm-adjusted interval | Common speech, F_m minus B, pp [95% CI] | Non-inferior (M = 1.0)? | F_m minus F, pp [95% CI] |",
     "|---:|---:|---|---:|---|---|---|---|"]
for N in (10, 25, 50):
    t = T[f"N{N}"]
    L.append(f"| {N} | {pp(t['Fm_minus_B_pp'])} | [{pp(t['unadjusted_95_ci_pp'][0])}, {pp(t['unadjusted_95_ci_pp'][1])}] | {t['holm_k']} | [{pp(t['holm_adjusted_ci_pp'][0])}, {pp(t['holm_adjusted_ci_pp'][1])}] | {pp(t['common_speech_diff_pp'])} [{pp(t['common_speech_ci_pp'][0])}, {pp(t['common_speech_ci_pp'][1])}] | {'yes' if t['common_noninferior'] else 'no'} | {pp(t['Fm_minus_F_pp'])} [{pp(t['Fm_minus_F_ci_pp'][0])}, {pp(t['Fm_minus_F_ci_pp'][1])}] |")
L += ["", "<!-- END SENSITIVITY -->"]
p = R / "RESULTS.md"; s = p.read_text(); blk = "\n".join(L)
if "<!-- BEGIN SENSITIVITY -->" in s:
    s = re.sub(r"<!-- BEGIN SENSITIVITY -->.*?<!-- END SENSITIVITY -->", lambda m: blk, s, flags=re.S)
else:
    m = "<!-- END PHASE4 -->"; assert s.count(m) == 1; s = s.replace(m, m + "\n\n" + blk)
p.write_text(s); print(blk)
