"""Phase 4: per-(N, seed) pause-matched synthetic corpora for arm F.

Re-assembles D from the cached Edge-TTS pieces (no new synthesis) using pause
statistics fitted on only the N real clips that F trains on (PLAN.md section 4,
fairness rule, and section 13 amendment of 2026-12-09).
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parents[1]; REPO = HERE.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE / "data_prep")); sys.path.insert(0, str(HERE / "scripts"))
from build_synth import (SEED, SR, OUT, real_pause_stats, split_pieces, wav_key, assemble_d, cliffs_delta)
from train_real import select_clips
from synth2real.slice_eval.features import descriptors_from_audio


def build(n: int, seed: int) -> dict:
    import librosa, soundfile as sf
    e21 = HERE / os.environ.get("S2R_DATA_DIR", "data/earnings21")
    pool = pd.read_parquet(e21 / "train_pool_short_manifest.parquet")
    real = select_clips(pool, n, seed)
    stats = real_pause_stats(real, e21)
    d = pd.read_parquet(OUT / "D/train_manifest.parquet")
    out = OUT / "F" / f"n{n}_seed{seed}"; (out / "wav").mkdir(parents=True, exist_ok=True)
    cache = OUT / "tts_cache"; recs = []
    for _, r in d.iterrows():
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{SEED}|{r['sentence']}|F|{n}|{seed}".encode()).digest()[:8], "little"))
        pieces = [librosa.load(cache / f"{wav_key(p, r['voice'])}.wav", sr=SR, mono=True)[0] for p in split_pieces(r["sentence"])]
        x = assemble_d(pieces, stats, rng)
        i = hashlib.sha256(f"F|{n}|{seed}|{r['sentence']}|{r['voice']}".encode()).hexdigest()[:16]
        path = out / "wav" / f"{i}.wav"; sf.write(str(path), x, SR, subtype="PCM_16")
        ds = descriptors_from_audio(x)
        recs.append({"id": i, "path": str(path.relative_to(REPO)).replace("\\", "/"), "sentence": r["sentence"], "voice": r["voice"],
                     "duration_sec": ds["duration_seconds"], "silence_fraction": ds["silence_fraction"], "source": "edge-tts"})
    df = pd.DataFrame(recs); df.to_parquet(out / "synthetic_manifest.parquet", index=False)
    rep = {"n_real": n, "seed": seed, "n_synthetic": len(df), "real_median_gap_db": stats["median_gap_db"],
           "silence_fraction_median_synthetic": float(df.silence_fraction.median()),
           "silence_fraction_median_real_n": float(np.median(stats["silence_fraction"])),
           "cliffs_delta_silence_vs_n_real": cliffs_delta(df.silence_fraction, stats["silence_fraction"]),
           "note": "reported, not a gate (PLAN.md section 13, 2026-12-09)"}
    (out / "corpus_report.json").write_text(json.dumps(rep, indent=2)); return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, required=True); ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args(); print(json.dumps(build(a.n, a.seed)))
