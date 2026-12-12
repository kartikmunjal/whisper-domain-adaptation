"""Regenerate the Phase 2 block of RESULTS.md from results/phase2/*.json."""
import json, re
from pathlib import Path
R = Path(__file__).resolve().parents[1]; D = R / "results/phase2"
pp = lambda v: f"{100*v:+.2f}"
def ov(f):
    r = json.loads((D / f).read_text()); return next(x for x in r["rows"] if x["slice"] == "overall")
rep = json.loads((D / "corpus_report.json").read_text()); a1 = json.loads((D / "corpus_report_attempt1.json").read_text())
L = ["<!-- BEGIN PHASE2 -->", "",
     "Scored on the **dev partition** (4 calls, 83 turns), five seeds per arm, repository LoRA config unchanged. C2 and D take their text from train-pool turns, so train-pool calls are not used for scoring (PLAN.md section 13). Intervals resample calls and are narrow here only because the seed-averaged predictions of the arms are very close to each other; with 4 calls they should not be read as precise.", "",
     "**Matching check** (`results/phase2/corpus_report.json`; attempt 1 in `corpus_report_attempt1.json`): |Cliff's delta| of silence fraction versus real train-pool clips, limit 0.147.", "",
     "| Corpus | Median silence fraction | Cliff's delta vs real | Result |", "|---|---:|---:|---|",
     f"| Real train-pool clips | {rep['real_silence_fraction_median']:.3f} | | |",
     f"| C2 (naive) | {rep['arms']['C2']['silence_fraction_median']:.3f} | {rep['arms']['C2']['cliffs_delta_silence_vs_real']:+.3f} | |",
     f"| D attempt 1 | {a1['arms']['D']['silence_fraction_median']:.3f} | {a1['arms']['D']['cliffs_delta_silence_vs_real']:+.3f} | failed, generator revised |",
     f"| D attempt 2 (trained) | {rep['arms']['D']['silence_fraction_median']:.3f} | {rep['arms']['D']['cliffs_delta_silence_vs_real']:+.3f} | passed |", "",
     "Naive synthesis has *more* silence than the real clips (median 0.236 against 0.122), because its clips are short single sentences with edge silence. The mismatch runs opposite to the 'real speech has more pauses' picture.", "",
     "| Contrast (dev overall WER) | Model | Reference | Difference, pp [95% CI] | Report |", "|---|---:|---:|---|---|"]
for name, f in [("C2 minus A", "C2_vs_A"), ("D minus A", "D_vs_A"), ("D minus C2 (H2)", "D_vs_C2"), ("D minus C", "D_vs_C"), ("C2 minus C (exploratory, not preregistered)", "C2_vs_C_exploratory")]:
    w = ov(f + ".json"); d = w["delta_model_minus_reference"]
    L.append(f"| {name} | {100*w['model']['estimate']:.2f}% | {100*w['reference']['estimate']:.2f}% | {pp(d['estimate'])} [{pp(d['ci_low'])}, {pp(d['ci_high'])}] | `{f}.json` |")
L += ["", "**H2 reading (PLAN.md section 7: supported if the adjusted interval for D minus C2 excludes zero on the negative side).** D minus C2 is positive: D is slightly worse than C2 on dev, so H2 is not supported on dev. Holm adjustment and the test partition come in Phase 4.", "",
      "**Stop rule reading (PLAN.md section 10).** D minus C2 does not exclude zero on the negative side. The slices (`results/phase2/D_vs_C2.json`, silence-fraction bands) show no band where D beats C2. The exploratory contrast C2 minus C is negative: C2 uses the same voices as C but real-sentence text instead of templates, and shows no regression against A (C2 minus A within 0.1 pp of zero), while C is worse than A on dev. That points at text and content rather than pauses as the driver, but it is one exploratory contrast on 4 calls and is not evidence on its own. Whether to continue is the owner's decision at this gate.", "",
      "Caveat on D versus C2: D also differs in being built from separately synthesised clause pieces, not only in its pauses (PLAN.md section 4).", "",
      "<!-- END PHASE2 -->"]
p = R / "RESULTS.md"; s = p.read_text(); blk = "\n".join(L)
if "<!-- BEGIN PHASE2 -->" in s:
    s = re.sub(r"<!-- BEGIN PHASE2 -->.*?<!-- END PHASE2 -->", lambda m: blk, s, flags=re.S)
else:
    s = s.replace("## Phase 2: pause matching (arms C2, D)\n\nnot run", "## Phase 2: pause matching (arms C2, D)\n\n" + blk)
p.write_text(s); print(blk)
