import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from synth2real.slice_eval import features, stats, wer
from synth2real.slice_eval.cli import main
from synth2real.slice_eval.manifest import assign_bins, fingerprint


# ---- WER ---------------------------------------------------------------
def test_clip_errors_hand_computed():
    out = wer.clip_errors(["the cat sat down", "Hello, world"],
                          ["the cat sat", "hello there big world"])
    assert out.errors.tolist() == [1, 2]          # 1 deletion; 2 insertions
    assert out.ref_words.tolist() == [4, 2]
    assert out.deletions.tolist() == [1, 0] and out.insertions.tolist() == [0, 2]


def test_empty_reference_is_rejected():
    with pytest.raises(ValueError):
        wer.clip_errors(["...", "a"], ["x", "a"])


def test_normalisation_matches_parent_repo():
    root = Path(__file__).resolve().parents[2]
    parent = root / "src" / "whisper_adapt" / "evaluation" / "wer.py"
    if not parent.exists():
        pytest.skip("parent repository not present")
    import sys
    pytest.importorskip("transformers")
    sys.path.insert(0, str(root / "src"))
    from whisper_adapt.evaluation.wer import _utterance_edit_arrays  # type: ignore
    refs = ["Gross margin was 41.5%, up 120 basis points.", "Thanks, Drew."]
    hyps = ["gross margin was 41.5 up 120 basis point", "thanks drew"]
    parent_err, parent_words = _utterance_edit_arrays(refs, hyps)
    mine = wer.clip_errors(refs, hyps)
    assert parent_err.tolist() == mine.errors.tolist()
    assert parent_words.tolist() == mine.ref_words.tolist()


# ---- statistics --------------------------------------------------------
def _toy():
    # 6 calls x 3 clips; system A makes 1 error per clip, B makes 0
    cluster = np.repeat(np.arange(6), 3)
    words = np.full(18, 10)
    return cluster, words, np.ones(18), np.zeros(18)


def test_pooled_estimate_and_zero_width_for_constant_systems():
    cluster, words, a, _ = _toy()
    r = stats.wer_interval(a, words, cluster, 6, np.ones(18, bool), n_resamples=2000, seed=1)
    assert r["estimate"] == pytest.approx(0.1)
    assert r["ci_low"] == pytest.approx(0.1) and r["ci_high"] == pytest.approx(0.1)


def test_paired_interval_excludes_zero_when_always_worse():
    cluster, words, a, b = _toy()
    r = stats.paired_interval(a, b, words, cluster, 6, np.ones(18, bool), n_resamples=2000, seed=1)
    assert r["estimate"] == pytest.approx(0.1) and r["ci_low"] > 0


def test_identical_systems_give_exactly_zero_difference():
    cluster, words, a, _ = _toy()
    r = stats.paired_interval(a, a, words, cluster, 6, np.ones(18, bool), n_resamples=500, seed=1)
    assert (r["estimate"], r["ci_low"], r["ci_high"]) == (0.0, 0.0, 0.0)


def test_seeded_and_clustered_interval_is_wider_than_clip_level():
    rng = np.random.default_rng(0)
    cluster = np.repeat(np.arange(8), 10)
    call_effect = np.repeat(rng.normal(0, 2, 8), 10)          # shared within a call
    err = np.clip(np.round(3 + call_effect + rng.normal(0, 0.5, 80)), 0, None)
    words = np.full(80, 20)
    mask = np.ones(80, bool)
    by_call = stats.wer_interval(err, words, cluster, 8, mask, n_resamples=4000, seed=3)
    by_clip = stats.wer_interval(err, words, np.arange(80), 80, mask, n_resamples=4000, seed=3)
    assert by_call["ci_high"] - by_call["ci_low"] > by_clip["ci_high"] - by_clip["ci_low"]
    again = stats.wer_interval(err, words, cluster, 8, mask, n_resamples=4000, seed=3)
    assert again == by_call


# ---- features ----------------------------------------------------------
def _tone(seconds, level=0.3):
    t = np.arange(int(16000 * seconds)) / 16000
    return (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_silence_fraction_orders_clips():
    talk = _tone(4)
    padded = np.concatenate([np.zeros(16000 * 4, np.float32), talk])
    a = features.descriptors_from_audio(talk)["silence_fraction"]
    b = features.descriptors_from_audio(padded)["silence_fraction"]
    assert a < 0.05 and 0.4 < b < 0.6


def test_assign_bins_quantile_and_edges():
    values = pd.Series(np.arange(9, dtype=float))
    labels, edges = assign_bins(values, {"method": "quantile", "n": 3})
    assert labels.value_counts().tolist() == [3, 3, 3]
    labels, _ = assign_bins(values, {"method": "edges", "edges": [0, 2.5, 8]})
    assert labels.nunique() == 2


# ---- end to end on a foreign manifest ---------------------------------
def test_cli_on_foreign_manifest(tmp_path, capsys):
    rng = np.random.default_rng(5)
    rows, ref_pred, mod_pred = [], {}, {}
    for call in range(5):
        for k in range(4):
            audio = np.concatenate([_tone(2), np.zeros(int(16000 * rng.uniform(0, 3)), np.float32)])
            path = tmp_path / f"c{call}_{k}.wav"
            sf.write(path, audio, 16000)
            text = "we saw basis points rise" if k == 0 else f"call {call} clip {k} went well today"
            uid = f"u{call}{k}"
            rows.append({"utt": uid, "wav": str(path), "ref_text": text, "session": f"s{call}"})
            ref_pred[uid] = text                                 # perfect reference
            mod_pred[uid] = text if k else "we saw basis"        # model errs on domain clips
    manifest = tmp_path / "m.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    (tmp_path / "vocab.txt").write_text("# terms\nbasis points\n")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("id_column: utt\naudio_column: wav\ntext_column: ref_text\n"
                   "cluster_column: session\ndomain_vocab: vocab.txt\n"
                   "bootstrap: {resamples: 500, seed: 1, ci: 0.95}\n"
                   "slices:\n  - {name: silence, feature: silence_fraction, bins: {method: quantile, n: 2}}\n")
    (tmp_path / "ref.json").write_text(json.dumps(ref_pred))
    (tmp_path / "mod.json").write_text(json.dumps(mod_pred))
    out = tmp_path / "report.json"
    code = main(["--manifest", str(manifest), "--config", str(cfg),
                 "--predictions", str(tmp_path / "mod.json"),
                 "--reference-predictions", str(tmp_path / "ref.json"),
                 "--out", str(out)])
    assert code == 0
    printed = capsys.readouterr().out
    assert "domain_terms" in printed and "common_speech" in printed and "silence" in printed
    report = json.loads(out.read_text())
    rows = {r["slice"]: r for r in report["rows"]}
    assert rows["overall"]["model"]["n_clusters"] == 5
    assert rows["common_speech"]["model"]["estimate"] == 0.0
    assert rows["domain_terms"]["model"]["estimate"] > 0
    assert rows["domain_terms"]["delta_model_minus_reference"]["ci_low"] > 0
    assert len(report["manifest"]["fingerprint"]) == 64


def test_fingerprint_is_order_independent():
    a = pd.DataFrame({"id": ["a", "b"], "x": [1, 2]})
    assert fingerprint(a) == fingerprint(a.iloc[::-1].reset_index(drop=True))
    assert fingerprint(a) != fingerprint(a.assign(x=[1, 3]))


def test_fingerprint_handles_list_columns():
    a = pd.DataFrame({"id": ["a", "b"], "terms": [np.array(["x", "y"]), np.array([], dtype=object)]})
    assert len(fingerprint(a)) == 64
    b = a.copy()
    b.at[0, "terms"] = np.array(["x", "z"])
    assert fingerprint(a) != fingerprint(b)
