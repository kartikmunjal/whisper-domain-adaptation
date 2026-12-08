#!/usr/bin/env python3
"""Write the Phase 0 block of RESULTS.md from the evaluator's report JSON.

The gate tests are the ones fixed in PLAN.md section 10 (G0a, G0b). Nothing is
typed by hand: every number comes from the report file named on the command line.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synth2real.slice_eval.report import render  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--results", default="synth2real/RESULTS.md")
    ap.add_argument("--manifest-summary", default=None, help="JSON line printed by cut_clips.py")
    args = ap.parse_args()
    rep = json.loads(Path(args.report).read_text(encoding="utf-8"))
    rows = rep["rows"]
    by_name = {r["slice"]: r for r in rows}
    overall = by_name["overall"]["delta_model_minus_reference"]
    g0a = overall["ci_low"] > 0
    silence = [r for r in rows if r["group"] == "silence_fraction"]
    g0b_bands = [(r["slice"], r["delta_model_minus_reference"]["ci_low"] > 0) for r in silence]
    g0b = any(flag for _, flag in g0b_bands)
    model, ref = rep["systems"]["model"], rep["systems"]["reference"]
    pct = lambda x: f"{100 * x:.2f}"  # noqa: E731
    lines = [
        f"Report: `{args.report}` (schema {rep['schema_version']}).",
        f"Manifest: `{rep['manifest']['path']}`, {rep['manifest']['n_clips']} turns, "
        f"fingerprint `{rep['manifest']['fingerprint']}`.",
        f"Config sha256 `{rep['config']['sha256']}`; vocabulary sha256 `{rep['config']['domain_vocab_sha256']}`.",
        f"Arm C: {model['n_trials']} adapters, per-seed overall WER % "
        + ", ".join(pct(w) for w in model["per_trial_overall_wer"]) + ".",
        f"Arm A: frozen `{ref['base']}`, overall WER % " + ", ".join(pct(w) for w in ref["per_trial_overall_wer"]) + ".",
        f"Adapter fingerprints: " + ", ".join(f"`{f[:12]}`" for f in model["adapter_fingerprints"]) + ".",
        "",
        "```",
        render(rows, "C (naive synthetic) versus A (frozen); intervals are 95%, calls resampled", True),
        "```",
        "",
        "Bin edges (computed on this manifest, as the Phase 0 config states):",
        "",
    ]
    for name, spec in rep["bin_edges"].items():
        lines.append(f"- {name} ({spec['feature']}): " + ", ".join(f"{e:.4g}" for e in spec["edges"]))
    lines += [
        "",
        "Gate (PLAN.md section 10):",
        "",
        f"- **G0a** (C minus A, overall, interval above zero): {overall['estimate'] * 100:+.2f} pp "
        f"[{overall['ci_low'] * 100:+.2f}, {overall['ci_high'] * 100:+.2f}] -> **{'met' if g0a else 'not met'}**.",
        "- **G0b** (silence-fraction slice, interval above zero in at least one band): "
        + "; ".join(f"{n}: {'above zero' if f else 'not above zero'}" for n, f in g0b_bands)
        + f" -> **{'met' if g0b else 'not met'}**.",
        f"- **Phase 0 gate: {'PASS' if (g0a and g0b) else 'FAIL'}.**",
        "",
        "Test partition: not used. Calls evaluated: train pool and dev (15 calls).",
    ]
    block = "\n".join(lines)
    path = Path(args.results)
    text = path.read_text(encoding="utf-8")
    new = re.sub(r"(<!-- BEGIN PHASE0 -->).*?(<!-- END PHASE0 -->)",
                 lambda m: f"{m.group(1)}\n{block}\n{m.group(2)}", text, flags=re.S)
    path.write_text(new, encoding="utf-8")
    print(block)


if __name__ == "__main__":
    main()
