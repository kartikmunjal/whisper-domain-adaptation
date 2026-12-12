"""Phase 3: classifier-selected arm E and random-half arm E0 (both subsets of D).

Classifier: logistic regression on acoustic descriptors, real train-pool clips
(label 1) versus D train clips (label 0), scored as P(real). Scores used for
ranking are out-of-fold from group k-fold (groups: call id for real clips, voice
for synthetic clips), so no clip is scored by a model that saw it. Keep share is
50%, fixed in PLAN.md section 4. Nothing here uses dev or test.

E  = the 147 D train clips with the highest P(real).
E0 = a seeded random 147 of the 294 D train clips.
Both reuse D's validation manifest for early stopping.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parents[1]; REPO = HERE.parent
sys.path.insert(0, str(REPO))
from synth2real.slice_eval.features import frame_levels_db, load_audio

SEED = 20261210
FEATURES = ["silence_fraction", "active_snr_db", "spectral_centroid_hz", "spectral_tilt_db", "voiced_fraction",
            "rms_dbfs", "pitch_median_hz", "pitch_range_semitones"]


def descriptors(a: np.ndarray, sr: int = 16_000) -> dict:
    import librosa
    lv = frame_levels_db(a); peak = lv.max()
    active = lv[(lv >= -80) & (lv >= peak - 50)]
    S = np.abs(librosa.stft(a, n_fft=512, hop_length=160)) + 1e-10
    freqs = librosa.fft_frequencies(sr=sr, n_fft=512)
    cent = float(np.mean((S * freqs[:, None]).sum(0) / S.sum(0)))
    spec = np.log10(S.mean(1)); tilt = float(np.polyfit(np.log10(freqs[1:]), 20 * spec[1:], 1)[0])
    f0, voiced, _ = librosa.pyin(a, fmin=65, fmax=400, sr=sr, frame_length=1024)
    f = f0[~np.isnan(f0)]
    return {"silence_fraction": float(np.mean(lv < peak - 40)),
            "active_snr_db": float(np.percentile(active, 90) - np.percentile(active, 10)) if len(active) > 1 else 0.0,
            "spectral_centroid_hz": cent, "spectral_tilt_db": tilt, "voiced_fraction": float(np.mean(voiced)),
            "rms_dbfs": float(20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-8)),
            "pitch_median_hz": float(np.median(f)) if len(f) else 0.0,
            "pitch_range_semitones": float(12 * np.log2(np.percentile(f, 95) / np.percentile(f, 5))) if len(f) > 5 else 0.0}


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    e21 = HERE / "data/earnings21"; syn = HERE / "data/synthetic"
    real = pd.read_parquet(e21 / "train_pool_short_manifest.parquet")
    d = pd.read_parquet(syn / "D/train_manifest.parquet")
    rows = []
    for _, r in real.iterrows():
        rows.append({"label": 1, "group": f"call:{r['call_id']}", "id": r["id"], **descriptors(load_audio(e21 / str(r["path"]).replace("\\", "/")))})
    for _, r in d.iterrows():
        rows.append({"label": 0, "group": f"voice:{r['voice']}", "id": r["id"], **descriptors(load_audio(REPO / r["path"]))})
    X = pd.DataFrame(rows); y = X.label.values
    oof = np.zeros(len(X))
    for tr, te in GroupKFold(n_splits=5).split(X, y, X.group):
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        m.fit(X.loc[tr, FEATURES], y[tr]); oof[te] = m.predict_proba(X.loc[te, FEATURES])[:, 1]
    X["p_real"] = oof
    auroc = float(roc_auc_score(y, oof))
    full = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(X[FEATURES], y)
    coef = dict(zip(FEATURES, map(float, full[-1].coef_[0])))
    s = X[X.label == 0].set_index("id")["p_real"]
    d = d.assign(p_real=d["id"].map(s))
    k = len(d) // 2
    e = d.sort_values(["p_real", "id"], ascending=[False, True]).head(k)
    e0 = d.sample(n=k, random_state=SEED)
    for name, part in (("E", e), ("E0", e0)):
        out = syn / name; out.mkdir(exist_ok=True)
        part.reset_index(drop=True).to_parquet(out / "train_manifest.parquet", index=False)
        pd.read_parquet(syn / "D/validation_manifest.parquet").to_parquet(out / "validation_manifest.parquet", index=False)
    cmp = {n: {"n": len(p), "silence_fraction_median": float(p.silence_fraction.median()), "duration_median_s": float(p.duration_sec.median()),
               "p_real_median": float(p.p_real.median())} for n, p in (("D", d), ("E", e), ("E0", e0))}
    rep = {"seed": SEED, "features": FEATURES, "oof_auroc_real_vs_D": auroc, "standardised_coefficients_full_fit": coef,
           "keep_share": 0.5, "arms": cmp, "e_e0_overlap": int(len(set(e["id"]) & set(e0["id"])))}
    (syn / "selection_report.json").write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=2))
    X.to_csv(syn / "selection_scores.csv", index=False)


if __name__ == "__main__":
    main()
