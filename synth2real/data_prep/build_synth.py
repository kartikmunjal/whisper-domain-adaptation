"""Build the Phase 2 synthetic corpora: arm C2 (naive) and arm D (pause-matched).

Both arms use the same sentences, voices and splits. Text comes only from
train-pool turns (PLAN.md section 3). Corpus size equals arm C's (294 train,
98 validation; results/phase0/armC_corpus_report.json).

C2: each sentence is synthesised as one utterance, no pause control.
D:  the sentence is split at clause punctuation, each piece is synthesised
    separately, pieces are trimmed and joined with silence whose lengths are drawn
    from the real train-pool pause distribution (leading, interior, trailing).
    Silence is filled with noise at the real median pause level, relative to the
    clip's loudest frame.

Quality filter: duration 1 to 20 s and not clipped, applied identically to both
arms. The repository's SNR and silence-ratio filters are NOT applied to D (they
would remove exactly the realism being added); their pass rates are recorded.
"""
from __future__ import annotations
import argparse, asyncio, hashlib, json, os, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO))
from synth2real.slice_eval.features import frame_levels_db, descriptors_from_audio, load_audio

SR = 16_000
SEED = 20261209
N_TRAIN, N_VAL = 294, 98   # K from results/phase0/armC_corpus_report.json
MIN_PAUSE_FRAMES = 10      # 100 ms at a 10 ms hop
OUT = HERE / os.environ.get("S2R_SYNTH_DIR", "data/synthetic")   # Earnings-22 replication sets S2R_SYNTH_DIR
ALLOWED = re.compile(r"^[A-Za-z0-9 ,.'?!%$&:;/()\-\"]+$")


def runs(mask):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j)); i = j
        else:
            i += 1
    return out


def real_pause_stats(pool_manifest: Path, audio_root: Path) -> dict:
    lead, trail, inter, gaps, sil, ifrac = [], [], [], [], [], []
    df = pool_manifest if isinstance(pool_manifest, pd.DataFrame) else pd.read_parquet(pool_manifest)
    for p in df["path"]:
        a = load_audio(audio_root / str(p).replace("\\", "/"))
        lv = frame_levels_db(a); peak = lv.max(); silent = lv < peak - 40.0
        sil.append(float(silent.mean()))
        ifrac.append(sum((e - s) for s, e in runs(silent) if s > 0 and e < len(lv) and e - s >= MIN_PAUSE_FRAMES) / len(lv))
        l0 = t0 = 0.0  # a clip with no edge silence contributes 0 (revision 1, PLAN.md section 13)
        for s, e in runs(silent):
            d = (e - s) * 0.01
            if s == 0:
                l0 = d
            elif e == len(lv):
                t0 = d
            elif e - s >= MIN_PAUSE_FRAMES:
                inter.append(d); gaps.append(float(peak - np.median(lv[s:e])))
        lead.append(l0); trail.append(t0)
    return {"n_clips": len(df), "leading_s": lead, "trailing_s": trail, "interior_s": inter,
            "interior_gap_db": gaps, "median_gap_db": float(np.median(gaps)),
            "silence_fraction": sil, "interior_fraction": ifrac,
            "interior_pauses_per_clip": len(inter) / len(df)}


def candidate_sentences(turns_path: Path, n: int) -> list[str]:
    t = pd.read_parquet(turns_path)
    t = t[t.partition == "train_pool"]
    seen, out = set(), []
    for text in t["sentence"]:
        for s in re.split(r"(?<=[.?!])\s+(?=[A-Z0-9\"'])", text.strip()):
            w = s.split()
            if 8 <= len(w) <= 35 and ALLOWED.match(s) and s not in seen:
                seen.add(s); out.append(s)
    out.sort(key=lambda s: hashlib.sha256(f"{SEED}|{s}".encode()).hexdigest())
    return out[:n]


def split_pieces(sentence: str) -> list[str]:
    parts = re.split(r"(?<=[,;:.?!])\s+", sentence)
    merged: list[str] = []
    for p in parts:
        if merged and len(p.split()) < 3:
            merged[-1] += " " + p
        else:
            merged.append(p)
    if len(merged) > 1 and len(merged[0].split()) < 3:
        merged[1] = merged[0] + " " + merged[1]; merged = merged[1:]
    return merged


async def tts_many(jobs: list[tuple[str, str, Path]], conc: int = 6) -> dict:
    from whisper_adapt.data.financial import _synthesize_one
    sem = asyncio.Semaphore(conc); failed = {}

    async def one(text, voice, path):
        if path.exists():
            return
        async with sem:
            for _ in range(4):
                if await _synthesize_one(text, voice, path):
                    return
                await asyncio.sleep(1.5)
            failed[str(path)] = text
    await asyncio.gather(*(one(*j) for j in jobs))
    return failed


def wav_key(text, voice):
    return hashlib.sha256(f"{text}|{voice}".encode()).hexdigest()[:16]


def assemble_d(pieces_audio, stats, rng):
    import librosa
    sp = []
    for a in pieces_audio:
        t, _ = librosa.effects.trim(a, top_db=40)
        sp.append(t.astype(np.float32))
    speech = np.concatenate(sp)
    lv = frame_levels_db(speech); peak_db = lv.max()
    noise_db = peak_db - stats["median_gap_db"]

    def gap(sec):
        n = int(round(sec * SR))
        x = rng.standard_normal(n).astype(np.float32)
        return x / (np.sqrt(np.mean(x ** 2)) + 1e-8) * (10 ** (noise_db / 20)) if n else x
    out = [gap(rng.choice(stats["leading_s"]))]
    if os.environ.get("S2R_D_REVISION", "1") == "2":
        # revision 2 (PLAN.md section 13, 2026-12-11): count the interior silence the TTS speech already has against the budget
        n_gaps = len(sp) - 1
        s_ins = 0.0
        if n_gaps:
            f = float(rng.choice(stats["interior_fraction"]))
            s_int = sum(e - s for s, e in runs(lv < peak_db - 40.0) if s > 0 and e < len(lv) and e - s >= MIN_PAUSE_FRAMES) * 0.01
            s_ins = max(0.0, (f * len(speech) / SR - s_int) / (1.0 - f))
        draws = np.array([rng.choice(stats["interior_s"]) for _ in range(n_gaps)], float)
        lens = draws * (s_ins / draws.sum()) if n_gaps and s_ins > 0 else np.zeros(n_gaps)
        for i, t in enumerate(sp):
            out.append(t)
            out.append(gap(lens[i]) if i < n_gaps else gap(rng.choice(stats["trailing_s"])))
    else:
      for i, t in enumerate(sp):
        out.append(t)
        out.append(gap(rng.choice(stats["interior_s"])) if i < len(sp) - 1 else gap(rng.choice(stats["trailing_s"])))
    y = np.concatenate(out)
    pk = float(np.max(np.abs(y)))
    return (y / max(pk / 0.99, 1.0)).astype(np.float32)


def cliffs_delta(x, y):
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).sum(); lt = (x[:, None] < y[None, :]).sum()
    return float((gt - lt) / (len(x) * len(y)))


def main():
    import soundfile as sf, librosa
    from whisper_adapt.data.financial import ALL_VOICES
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-root", default=str(HERE / os.environ.get("S2R_DATA_DIR", "data/earnings21")))
    a = ap.parse_args()
    root = Path(a.audio_root)
    OUT.mkdir(parents=True, exist_ok=True)
    stats = real_pause_stats(root / "train_pool_short_manifest.parquet", root)
    (OUT / "real_pause_stats.json").write_text(json.dumps(stats))
    print("real pause stats", {k: v for k, v in stats.items() if not isinstance(v, list)}, flush=True)

    n_need = N_TRAIN + N_VAL
    cands = candidate_sentences(root / "turns.parquet", int(n_need * 1.35))
    voices = {"train": ALL_VOICES[:8], "validation": ALL_VOICES[8:10]}
    cache = OUT / "tts_cache"; cache.mkdir(exist_ok=True)
    plan = []
    for i, s in enumerate(cands):
        split = "train" if i < int(N_TRAIN * 1.35) else "validation"
        k = i if split == "train" else i - int(N_TRAIN * 1.35)
        v = voices[split][k % len(voices[split])]
        plan.append({"sentence": s, "split": split, "voice": v, "pieces": split_pieces(s)})
    jobs = []
    for r in plan:
        jobs.append((r["sentence"], r["voice"], cache / f"{wav_key(r['sentence'], r['voice'])}.wav"))
        for p in r["pieces"]:
            jobs.append((p, r["voice"], cache / f"{wav_key(p, r['voice'])}.wav"))
    failed = asyncio.run(tts_many(jobs))
    print("tts failures", len(failed), flush=True)

    rows = {"C2": [], "D": []}
    for r in plan:
        w = cache / f"{wav_key(r['sentence'], r['voice'])}.wav"
        if str(w) in failed or any(str(cache / f"{wav_key(p, r['voice'])}.wav") in failed for p in r["pieces"]):
            continue
        c2 = librosa.load(w, sr=SR, mono=True)[0]
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{SEED}|{r['sentence']}".encode()).digest()[:8], "little"))
        d = assemble_d([librosa.load(cache / f"{wav_key(p, r['voice'])}.wav", sr=SR, mono=True)[0] for p in r["pieces"]], stats, rng)
        ok = all(1.0 <= len(x) / SR <= 20.0 and np.mean(np.abs(x) >= 0.99) <= 0.001 for x in (c2, d))
        if ok:
            r["audio"] = {"C2": c2.astype(np.float32), "D": d}
            rows["C2"].append(r)
    quota = {"train": N_TRAIN, "validation": N_VAL}
    kept = []
    for split in quota:
        kept += [r for r in rows["C2"] if r["split"] == split][:quota[split]]
    for sp, q in quota.items():
        if sum(r["split"] == sp for r in kept) < q:
            raise SystemExit(f"not enough passing candidates for {sp}")
    report = {"seed": SEED, "n_candidates": len(plan), "n_passing_both": len(rows["C2"]),
              "n_train": N_TRAIN, "n_validation": N_VAL, "real_median_gap_db": stats["median_gap_db"],
              "real_interior_pauses_per_clip": stats["interior_pauses_per_clip"],
              "sentence_set_sha256": hashlib.sha256("\n".join(sorted(r["sentence"] for r in kept)).encode()).hexdigest(),
              "tts_voices": voices, "arms": {}}
    from whisper_adapt.data.medical import QualityThresholds, check_quality
    th = QualityThresholds(min_snr_db=20.0, max_silence_ratio=0.50, min_duration_sec=1.0, max_duration_sec=20.0)
    for arm in ("C2", "D"):
        wav_dir = OUT / arm / "wav"; wav_dir.mkdir(parents=True, exist_ok=True)
        recs = []
        for r in kept:
            x = r["audio"][arm]
            i = hashlib.sha256(f"{arm}|{r['sentence']}|{r['voice']}".encode()).hexdigest()[:16]
            p = wav_dir / f"{i}.wav"; sf.write(str(p), x, SR, subtype="PCM_16")
            ds = descriptors_from_audio(x)
            q = check_quality(x, SR, th)
            recs.append({"id": i, "path": str(p.relative_to(REPO)).replace("\\", "/"), "sentence": r["sentence"],
                         "voice": r["voice"], "split": r["split"], "n_pieces": len(r["pieces"]),
                         "duration_sec": ds["duration_seconds"], "silence_fraction": ds["silence_fraction"],
                         "repo_quality_pass": bool(q.passes), "source": "edge-tts"})
        df = pd.DataFrame(recs)
        for sp in quota:
            df[df.split == sp].reset_index(drop=True).to_parquet(OUT / arm / f"{sp}_manifest.parquet", index=False)
        tr = df[df.split == "train"]
        report["arms"][arm] = {
            "silence_fraction_median": float(tr.silence_fraction.median()),
            "silence_fraction_iqr": [float(tr.silence_fraction.quantile(.25)), float(tr.silence_fraction.quantile(.75))],
            "duration_median_s": float(tr.duration_sec.median()),
            "cliffs_delta_silence_vs_real": cliffs_delta(tr.silence_fraction, stats["silence_fraction"]),
            "repo_quality_pass_rate": float(tr.repo_quality_pass.mean())}
    import subprocess
    report["generator"] = {"d_revision": os.environ.get("S2R_D_REVISION", "1"),
                           "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
                           "git_dirty": bool(subprocess.run(["git", "status", "--porcelain", "-uno"], cwd=REPO, capture_output=True, text=True).stdout.strip())}
    report["real_silence_fraction_median"] = float(np.median(stats["silence_fraction"]))
    report["matching_check"] = {"rule": "abs(Cliff's delta) of silence fraction, D train vs real train-pool, below 0.147",
                                "value": report["arms"]["D"]["cliffs_delta_silence_vs_real"],
                                "passes": abs(report["arms"]["D"]["cliffs_delta_silence_vs_real"]) < 0.147}
    (OUT / "corpus_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
