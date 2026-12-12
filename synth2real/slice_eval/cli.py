"""Command line: python -m synth2real.slice_eval --manifest M --config C [...]"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from .manifest import (add_features, fingerprint, load_config, load_vocab,
                       read_manifest, validate)
from .report import compute_rows, render
from .transcribe import (adapter_fingerprint, cache_key, load_predictions,
                         sha256_file, transcribe_manifest)
from .wer import clip_errors


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m synth2real.slice_eval",
        description="Overall, domain-term, common-speech and per-slice WER with "
                    "call-clustered paired bootstrap CIs against a reference model.")
    p.add_argument("--manifest", required=True, help="parquet/csv/jsonl with id, path, sentence (+ call_id)")
    p.add_argument("--config", default=None, help="metric config YAML (defaults are used if omitted)")
    p.add_argument("--model", default="openai/whisper-small", help="HF model id of the base model")
    p.add_argument("--adapter", action="append", default=[],
                   help="LoRA adapter dir; repeat for several seeds (per-clip errors are averaged)")
    p.add_argument("--predictions", action="append", default=[],
                   help="score existing predictions instead of running the model; repeat for trials")
    p.add_argument("--reference-model", default=None, help="base model id for the reference system")
    p.add_argument("--reference-adapter", action="append", default=[])
    p.add_argument("--reference-predictions", action="append", default=[])
    p.add_argument("--audio-root", default=None)
    p.add_argument("--cache-dir", default=".slice_eval_cache")
    p.add_argument("--out", default=None, help="write the full JSON report here")
    p.add_argument("--label", default="model")
    p.add_argument("--reference-label", default="reference")
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--chunk-seconds", type=float, default=30.0)
    p.add_argument("--stride-seconds", type=float, default=5.0)
    p.add_argument("--resamples", type=int, default=None, help="override config bootstrap resamples")
    return p.parse_args(argv)


def _system_predictions(args, df, cfg, manifest_fp, model_id, adapters, prediction_files):
    """List of {id: hypothesis}, one per trial."""
    if prediction_files:
        return [load_predictions(f) for f in prediction_files], [None] * len(prediction_files)
    trials, fps = [], []
    decode = {"chunk_s": args.chunk_seconds, "stride_s": args.stride_seconds, "lang": "en"}
    for adapter in (adapters or [None]):
        key = cache_key(model_id, adapter, manifest_fp, decode)
        cache = Path(args.cache_dir) / f"{key}.json"
        if cache.is_file():
            preds = json.loads(cache.read_text(encoding="utf-8"))["predictions"]
        else:
            preds = transcribe_manifest(
                df, id_column=cfg["id_column"], audio_column=cfg["audio_column"],
                audio_root=args.audio_root, model_id=model_id, adapter_path=adapter,
                device=args.device, batch_size=args.batch_size,
                chunk_s=args.chunk_seconds, stride_s=args.stride_seconds)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"model": model_id, "adapter": adapter,
                                         "manifest_fingerprint": manifest_fp,
                                         "decode": decode, "predictions": preds}, indent=1),
                             encoding="utf-8")
        trials.append(preds)
        fps.append(adapter_fingerprint(adapter))
    return trials, fps


def _errors(df, cfg, trials):
    ids = df[cfg["id_column"]].astype(str).tolist()
    refs = df[cfg["text_column"]].astype(str).tolist()
    per_trial = []
    for preds in trials:
        missing = [i for i in ids if i not in preds]
        if missing:
            raise ValueError(f"{len(missing)} manifest ids have no prediction, e.g. {missing[:3]}")
        per_trial.append(clip_errors(refs, [preds[i] for i in ids]))
    errors = np.mean([t.errors for t in per_trial], axis=0)
    return errors, per_trial[0].ref_words, [float(t.errors.sum() / t.ref_words.sum()) for t in per_trial]


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, cwd=Path(__file__).parent).stdout.strip()
    except Exception:
        return None


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.resamples:
        cfg["bootstrap"]["resamples"] = args.resamples
    df = read_manifest(args.manifest).reset_index(drop=True)
    validate(df, cfg)
    manifest_fp = fingerprint(df)
    df = add_features(df, cfg, args.audio_root)
    vocab = load_vocab(cfg["domain_vocab_path"])

    trials, adapter_fps = _system_predictions(args, df, cfg, manifest_fp, args.model,
                                              args.adapter, args.predictions)
    model_err, ref_words, model_trial_wer = _errors(df, cfg, trials)

    have_ref = bool(args.reference_predictions or args.reference_model or args.reference_adapter)
    ref_err, ref_trial_wer, ref_fps = None, None, []
    if have_ref:
        r_trials, ref_fps = _system_predictions(
            args, df, cfg, manifest_fp, args.reference_model or args.model,
            args.reference_adapter, args.reference_predictions)
        ref_err, ref_words_r, ref_trial_wer = _errors(df, cfg, r_trials)
        assert np.array_equal(ref_words, ref_words_r)

    rows, edges = compute_rows(df, cfg, vocab, model_err, ref_err, ref_words)
    header = (f"manifest {Path(args.manifest).name}  fingerprint {manifest_fp[:16]}  "
              f"{len(df)} clips  trials: {args.label}={len(trials)}"
              + (f", {args.reference_label}={len(r_trials)}" if have_ref else "")
              + f"  bootstrap {cfg['bootstrap']['resamples']} resamples over "
                f"{'calls' if cfg['cluster_column'] in df.columns else 'clips'}")
    print(render(rows, header, have_ref))
    print(f"\nper-trial overall WER % ({args.label}): "
          + ", ".join(f"{100 * w:.2f}" for w in model_trial_wer))
    if ref_trial_wer:
        print(f"per-trial overall WER % ({args.reference_label}): "
              + ", ".join(f"{100 * w:.2f}" for w in ref_trial_wer))

    if args.out:
        cfg_text = json.dumps(cfg, sort_keys=True)
        report = {
            "schema_version": 1,
            "manifest": {"path": str(args.manifest), "fingerprint": manifest_fp, "n_clips": len(df)},
            "config": {"path": args.config, "sha256": hashlib.sha256(cfg_text.encode()).hexdigest(),
                       "resolved": cfg,
                       "domain_vocab_sha256": sha256_file(cfg["domain_vocab_path"]) if cfg["domain_vocab_path"] else None},
            "systems": {
                "model": {"label": args.label, "base": args.model, "adapters": args.adapter,
                          "adapter_fingerprints": adapter_fps, "prediction_files": args.predictions,
                          "n_trials": len(trials), "per_trial_overall_wer": model_trial_wer},
                "reference": ({"label": args.reference_label, "base": args.reference_model or args.model,
                               "adapters": args.reference_adapter, "adapter_fingerprints": ref_fps,
                               "prediction_files": args.reference_predictions,
                               "n_trials": len(r_trials), "per_trial_overall_wer": ref_trial_wer}
                              if have_ref else None)},
            "bin_edges": edges,
            "rows": rows,
            "per_clip": [{"id": str(i), "cluster": str(c), "ref_words": int(w),
                          "model_errors": float(e),
                          "reference_errors": None if ref_err is None else float(r)}
                         for i, c, w, e, r in zip(
                             df[cfg["id_column"]], df[cfg["cluster_column"]] if cfg["cluster_column"] in df.columns else df[cfg["id_column"]],
                             ref_words, model_err, ref_err if ref_err is not None else [None] * len(df))],
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "git_commit": _git_commit()},
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"\nreport written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
