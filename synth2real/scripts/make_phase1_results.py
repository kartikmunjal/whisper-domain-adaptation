"""Regenerate the Phase 1 block of RESULTS.md from synth2real/results/phase1/*.json."""
import json, re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
D = R / "results/phase1"
pp = lambda v: f"{100*v:+.2f}"
def row(f):
    r = json.loads((D / f).read_text()); return r, next(x for x in r["rows"] if x["slice"] == "overall")
cal = json.loads((D / "calibration.json").read_text())
L = ["<!-- BEGIN PHASE1 -->", "",
     "Scored on the **dev partition** (4 calls, 83 turns; PLAN.md section 13), five seeds per budget, 100 optimizer steps at effective batch 8. Intervals resample calls (4 clusters), so they are wide. Test was not decoded.", "",
     "**Step-count calibration** (B, N=50, seed 11, dev overall WER; `results/phase1/calibration.json`): " +
     ", ".join(f"{s} steps {100*v:.2f}%" for s, v in cal["grid_dev_overall_wer"].items()) + f". Chosen: {cal['chosen_steps']}. The grid is not monotone; the choice rests on one seed.", "",
     "| Arm | Dev overall WER (mean of 5 seeds) | Minus A (pp) [95% CI] | Report |", "|---|---:|---|---|"]
r, w = row("curve_B10_vs_A.json")
L.append(f"| A frozen | {100*w['reference']['estimate']:.2f}% | | `curve_B10_vs_A.json` |")
for n in (10, 25, 50, 100):
    f = f"curve_B{n}_vs_A.json"; r, w = row(f); d = w["delta_model_minus_reference"]
    L.append(f"| B({n}) | {100*w['model']['estimate']:.2f}% | {pp(d['estimate'])} [{pp(d['ci_low'])}, {pp(d['ci_high'])}] | `{f}` |")
r, w = row("curve_B100_vs_B10.json"); d = w["delta_model_minus_reference"]
L += ["", f"B(100) minus B(10): {pp(d['estimate'])} pp [{pp(d['ci_low'])}, {pp(d['ci_high'])}] (`curve_B100_vs_B10.json`). Holm adjustment is applied only in Phase 4 on test; these dev numbers are unadjusted.", "",
      "Stop-rule reading (PLAN.md section 7: flat if the interval for B(100) minus A includes zero): see the B(100) row. Per-run reports: `results/phase1/B_n*_seed*.json`; adapters and run provenance stay on the training machine (`checkpoints/`, gitignored).", "",
      "<!-- END PHASE1 -->"]
p = R / "RESULTS.md"; s = p.read_text()
blk = "\n".join(L)
if "<!-- BEGIN PHASE1 -->" in s:
    s = re.sub(r"<!-- BEGIN PHASE1 -->.*?<!-- END PHASE1 -->", lambda m: blk, s, flags=re.S)
else:
    s = s.replace("## Phase 1: real-only data efficiency (arm B)\n\nnot run", "## Phase 1: real-only data efficiency (arm B)\n\n" + blk)
p.write_text(s); print(blk)
