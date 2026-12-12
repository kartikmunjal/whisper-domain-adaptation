"""Exploratory (not preregistered): were the seeds that land near frozen actually trained?
Joins results/training_health/training_stats.json with per-seed test WERs from the committed reports."""
import json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; SEEDS = [11, 22, 33, 44, 55]
stats = {r["run"]: r for r in json.loads((R / "results/training_health/training_stats.json").read_text())}
prof = {x["adapter"].split("synth2real")[-1].strip("\\/").replace("\\", "/").rsplit("/adapter", 1)[0]: x for x in json.loads((R / "results/training_health/error_profile.json").read_text())}


def wers(path):
    r = json.loads(path.read_text()); return [100 * x for x in r["systems"]["model"]["per_trial_overall_wer"]], 100 * next(x for x in r["rows"] if x["slice"] == "overall")["reference"]["estimate"]


rows = []
def add(arm, n, report, dirfn):
    w, ref = wers(R / report)
    for s, wer in zip(SEEDS, w):
        st = stats.get(dirfn(s))
        r = {**(st or {}), "arm": arm, "n": n, "seed": s, "test_wer": wer}
        ep = prof.get(dirfn(s))
        if ep:
            r.update({"S": ep["S"], "D": ep["D"], "I": ep["I"], "rep_clips": ep["n_clips_hyp_gt_1p5x_ref"]})
        rows.append(r)
P4, SN = "results/phase4/", "results/sensitivity/"
for n in (10, 25, 50, 100): add("B", n, f"{P4}B{n}_vs_A.json", lambda s, n=n: f"armB/n{n}_seed{s}")
for a in ("C2", "D", "E", "E0"): add(a, None, f"{P4}{a}_vs_A.json", lambda s, a=a: f"{a}/seed_{s}")
add("C", None, f"{P4}C_vs_A.json", lambda s: f"armC/seed_{s}")
for n in (10, 25, 50): add("F", n, f"{P4}F{n}_vs_A.json", lambda s, n=n: f"armF/n{n}_seed{s}")
for n in (10, 25, 50): add("Fm", n, f"{SN}SENS_Fm{n}_vs_B{n}.json", lambda s, n=n: f"armFm/n{n}_seed{s}")
FROZEN = wers(R / f"{P4}B10_vs_A.json")[1]
f = lambda v, d=2: "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"
print(f"frozen test WER {FROZEN:.2f}%; 'near frozen' = within 1.0 pp of frozen (fixed here, before looking at the table)\n")
print("| arm | N | seed | test WER | near frozen | update norm | loss first | loss last3 | max grad norm | lr first | lr last | non-finite grad_norm | S | D | I | clips with hyp > 1.5x ref |")
print("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for r in rows:
    near = "YES" if abs(r["test_wer"] - FROZEN) <= 1.0 else ""
    print(f"| {r['arm']} | {r['n'] or ''} | {r['seed']} | {r['test_wer']:.2f} | {near} | {f(r.get('delta_fro_total'))} | {f(r.get('loss_first'))} | {f(r.get('loss_last3_mean'),3)} | {f(r.get('grad_norm_max'))} | {f(r.get('lr_first'),6)} | {f(r.get('lr_last'),6)} | {r.get('n_nonfinite_logged_values','')} | {r.get('S','')} | {r.get('D','')} | {r.get('I','')} | {r.get('rep_clips','')} |")
# group comparisons for real-trained arms
print()
for arms in (("B", "F", "Fm"),):
    sel = [r for r in rows if r["arm"] in arms and "delta_fro_total" in r]
    near = [r for r in sel if abs(r["test_wer"] - FROZEN) <= 1.0]; rest = [r for r in sel if abs(r["test_wer"] - FROZEN) > 1.0]
    for k in ("delta_fro_total", "loss_last3_mean", "grad_norm_max", "loss_first"):
        a = [r[k] for r in near if r.get(k) is not None]; b = [r[k] for r in rest if r.get(k) is not None]
        print(f"{'/'.join(arms)} {k}: near-frozen n={len(a)} mean {np.mean(a) if a else float('nan'):.3f} | others n={len(b)} mean {np.mean(b) if b else float('nan'):.3f}")
