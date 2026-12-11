#!/usr/bin/env python3
"""Cut turn audio from the pinned Earnings-21 mirror and write a manifest.

Reads turns.parquet and splits.json from build_turns.py. Audio is fetched from
the Hugging Face dataset at the pinned revision (or --audio-dir), cut to the
turn boundaries, and written as 16 kHz mono PCM_16. Nothing here uses model
output. Written audio carries CC BY-SA 4.0 obligations (see README.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from build_turns import HF_DATASET, HF_REVISION, PER_CALL_CAP, SPLIT_SEED, TRAIN_CLIP_MAX_S, cap_turns


def audio_path(call_id: str, audio_dir: str | None, ext: str = "wav") -> str:
    if audio_dir:
        return str(Path(audio_dir) / f"{call_id}.{ext}")
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_DATASET, f"wav/{call_id}.wav", repo_type="dataset", revision=HF_REVISION)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="synth2real/data/earnings21")
    ap.add_argument("--partitions", nargs="+", required=True, help="e.g. train_pool dev")
    ap.add_argument("--selection", choices=["eval_capped", "short_all", "long_trainpool"], required=True,
                    help="eval_capped: all domain turns + seeded sample to PER_CALL_CAP per call "
                         "(5-300 s); short_all: every turn of <=30 s (training pool)")
    ap.add_argument("--name", required=True, help="output manifest name")
    ap.add_argument("--audio-dir", default=None)
    ap.add_argument("--audio-ext", default="wav", help="source audio extension under --audio-dir (Earnings-22: mp3)")
    args = ap.parse_args()
    root = Path(args.data_dir)
    turns = pd.read_parquet(root / "turns.parquet")
    turns = turns[turns.partition.isin(args.partitions)]
    if args.selection == "short_all":
        turns = turns[turns.duration_seconds <= TRAIN_CLIP_MAX_S].sort_values(
            ["call_id", "source_start_seconds"]).reset_index(drop=True)
    elif args.selection == "long_trainpool":
        # PLAN.md section 13, v2 amendment 2: turns above 30 s that no adapter trained on
        turns = turns[(turns.duration_seconds > TRAIN_CLIP_MAX_S) & (turns.duration_seconds <= 300)
                      & (turns.n_words >= 8)]
        turns = pd.concat([g.sample(frac=1.0, random_state=20261210).head(10)
                           for _, g in turns.groupby("call_id", sort=True)])
        turns = turns.sort_values(["call_id", "source_start_seconds"]).reset_index(drop=True)
    else:
        turns = cap_turns(turns, PER_CALL_CAP, SPLIT_SEED)
    wav_dir = root / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for call_id, part in turns.groupby("call_id", sort=True):
        with sf.SoundFile(audio_path(call_id, args.audio_dir, args.audio_ext)) as src:
            sr = src.samplerate
            for r in part.to_dict("records"):
                clip_id = hashlib.sha256(
                    f"{call_id}|{r['source_start_seconds']:.6f}|{r['source_end_seconds']:.6f}".encode()
                ).hexdigest()[:16]
                path = wav_dir / f"{clip_id}.wav"
                if not path.exists():
                    src.seek(round(r["source_start_seconds"] * sr))
                    samples = src.read(round(r["duration_seconds"] * sr))
                    if samples.ndim > 1:
                        samples = samples.mean(axis=1)
                    sf.write(path, samples, sr, subtype="PCM_16")
                rows.append({**r, "id": clip_id, "path": str(path.relative_to(root)),
                             "matched_domain_terms": "|".join(r["matched_domain_terms"]),
                             "sample_rate": sr,
                             "audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = pd.DataFrame(rows)
    manifest.to_parquet(root / f"{args.name}_manifest.parquet", index=False)
    print(json.dumps({"manifest": args.name, "n_clips": len(manifest),
                      "n_calls": int(manifest.call_id.nunique()),
                      "n_domain": int(manifest.is_domain.sum()),
                      "hours": round(float(manifest.duration_seconds.sum()) / 3600, 3)}))


if __name__ == "__main__":
    main()
