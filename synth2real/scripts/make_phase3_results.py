"""Regenerate the Phase 3 block of RESULTS.md from results/phase3/*.json."""
import json, re
from pathlib import Path
R = Path(__file__).resolve().parents[1]; D = R / "results/phase3"
pp = lambda v: f"{100*v:+.2f}"
s_rep = json.loads((D / "selection_report.json").read_text())
def ov(f):
    r = json.loads((D / f).read_text()); return next(x for x in r["rows"] if x["slice"] == "overall")
a = s_rep["arms"]
L = ["<!-- BEGIN PHASE3 -->", "",
     "Scored on the **dev partition** (4 calls, 83 turns), five seeds per arm, repository LoRA config unchanged (E and E0 have 147 training clips, so 5 epochs is about half the optimizer steps of D). Both arms reuse D's validation set. Test was not decoded.", "",
     f"**Classifier** (`results/phase3/selection_report.json`, `data/synthetic/selection_scores.csv`): logistic regression on {len(s_rep['features'])} acoustic descriptors, real train-pool clips versus D train clips, out-of-fold AUROC **{s_rep['oof_auroc_real_vs_D']:.4f}** (real grouped by call, synthetic by voice). The two classes are almost perfectly separable, so even after pause matching D is far from real on these descriptors.", "",
     "| Set | Clips | Median P(real) | Median silence fraction | Median duration (s) |", "|---|---:|---:|---:|---:|"]
for n in ("D", "E", "E0"):
    L.append(f"| {n} | {a[n]['n']} | {a[n]['p_real_median']:.4f} | {a[n]['silence_fraction_median']:.3f} | {a[n]['duration_median_s']:.2f} |")
L += ["", f"E and E0 share {s_rep['e_e0_overlap']} of 147 clips. E keeps the least synthetic-looking clips, but all of them still score as clearly synthetic.", "",
      "| Contrast (dev overall WER) | Model | Reference | Difference, pp [95% CI] | Report |", "|---|---:|---:|---|---|"]
for name, f in [("E minus A", "E_vs_A"), ("E0 minus A", "E0_vs_A"), ("E minus E0 (H3)", "E_vs_E0"), ("E minus D (arm F choice)", "E_vs_D"), ("E0 minus D", "E0_vs_D")]:
    w = ov(f + ".json"); d = w["delta_model_minus_reference"]
    L.append(f"| {name} | {100*w['model']['estimate']:.2f}% | {100*w['reference']['estimate']:.2f}% | {pp(d['estimate'])} [{pp(d['ci_low'])}, {pp(d['ci_high'])}] | `{f}.json` |")
e = ov("E_vs_E0.json")["delta_model_minus_reference"]; ed = ov("E_vs_D.json")["delta_model_minus_reference"]
L += ["", f"**H3 reading (supported if the adjusted interval for E minus E0 excludes zero on the negative side).** E minus E0 is {pp(e['estimate'])} pp with an interval that includes zero and points the wrong way, so H3 is not supported on dev. Selection by this classifier did not beat a random half of the same corpus.", "",
      f"**Arm F choice (PLAN.md section 8: E only if E beats D with an interval excluding zero).** E minus D is {pp(ed['estimate'])} pp [{pp(ed['ci_low'])}, {pp(ed['ci_high'])}], which does not exclude zero in the favourable direction. **Arm F will use D.**", "",
      "Across Phases 0 to 3 on dev, no synthetic-only arm (C2, D, E, E0) is better than the frozen model by an interval that excludes zero; see the per-phase tables. Phase 4 (arm F, the sealed test evaluation, Holm correction, out-of-domain check) is the remaining work and has not started.", "",
      "<!-- END PHASE3 -->"]
p = R / "RESULTS.md"; s = p.read_text(); blk = "\n".join(L)
if "<!-- BEGIN PHASE3 -->" in s:
    s = re.sub(r"<!-- BEGIN PHASE3 -->.*?<!-- END PHASE3 -->", lambda m: blk, s, flags=re.S)
else:
    assert "## Phase 3: learned selection (arms E0, E)\n\nnot run" in s
    s = s.replace("## Phase 3: learned selection (arms E0, E)\n\nnot run", "## Phase 3: learned selection (arms E0, E)\n\n" + blk)
p.write_text(s); print(blk[:200])
