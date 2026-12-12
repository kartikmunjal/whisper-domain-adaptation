"""Phase 1 orchestrator (arm B). Resumable: skips finished adapters and reports.

1. Calibrate the step count: B at N=50, seed 11, steps in GRID, scored on the dev
   partition only. The step count with the lowest dev overall WER is fixed for all
   B runs (PLAN.md section 5 and 8). Ties go to the smaller step count.
2. Train B at N in {10, 25, 50, 100} for seeds 11..55 with that step count and
   score each adapter on dev.
Test calls are never decoded here.
"""
import json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
GRID, BUDGETS, SEEDS = [50, 100, 200, 400], [10, 25, 50, 100], [11, 22, 33, 44, 55]
CK = ROOT / "checkpoints/synth2real/armB"
RES = ROOT / "synth2real/results/phase1"
DEV = "synth2real/data/earnings21/dev_manifest.parquet"


def run(*cmd):
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT)
    if r.returncode:
        raise SystemExit(f"failed: {cmd}")


def train(n, seed, steps, tag):
    out = CK / tag
    if (out / "adapter").exists():
        return out / "adapter"
    run(PY, "synth2real/scripts/train_real.py", "--n", n, "--seed", seed, "--steps", steps, "--output-dir", out)
    return out / "adapter"


def score(adapters, report):
    if report.exists():
        return json.loads(report.read_text())
    args = []
    for ad in adapters:
        args += ["--adapter", ad]
    report.parent.mkdir(parents=True, exist_ok=True)
    run(PY, "-m", "synth2real.slice_eval", "--manifest", DEV, "--audio-root", "synth2real/data/earnings21",
        "--config", "synth2real/configs/metrics_earnings21.yaml", "--model", "openai/whisper-small", *args,
        "--reference-model", "openai/whisper-small", "--label", "B", "--reference-label", "A frozen",
        "--cache-dir", "synth2real/.slice_eval_cache", "--batch-size", "4", "--out", report)
    return json.loads(report.read_text())


def overall(rep):
    row = next(r for r in rep["rows"] if r["slice"] == "overall")
    return row["model"]["estimate"]


def main():
    cal = {}
    for s in GRID:
        ad = train(50, 11, s, f"calib_n50_seed11_steps{s}")
        cal[s] = overall(score([ad], RES / f"calib_steps{s}.json"))
        print("CALIB", s, cal[s], flush=True)
    best = min(sorted(cal), key=lambda s: (cal[s], s))
    (RES / "calibration.json").write_text(json.dumps({"grid_dev_overall_wer": cal, "chosen_steps": best,
        "rule": "lowest dev overall WER, ties to the smaller step count", "n": 50, "seed": 11}, indent=2))
    print("CHOSEN_STEPS", best, flush=True)
    for n in BUDGETS:
        for seed in SEEDS:
            ad = train(n, seed, best, f"n{n}_seed{seed}")
            score([ad], RES / f"B_n{n}_seed{seed}.json")
            print("DONE", n, seed, flush=True)
    print("PHASE1_DONE")


if __name__ == "__main__":
    main()
