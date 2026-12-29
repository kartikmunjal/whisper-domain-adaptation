# synth2real

Write-up: [Synthetic speech didn't help, and two decoding problems almost fooled me](POST.md)

Can synthetic speech that is matched to real recordings make a Whisper-small LoRA
adapter beat one trained on a handful of real clips, on calls it has never seen?

This folder is self-contained: it holds the preregistration, the evaluator, the
data-preparation scripts and the results. It continues an earlier
diagnosis in the parent repository (`whisper-domain-adaptation`), where adapters
trained on synthetic financial speech regressed on real Earnings-21 audio. Code
in the parent repository (`scripts/run_finetune.py`, `src/whisper_adapt`) is
reused unchanged for training; nothing in this folder depends on it for evaluation.

## Current evidence (v2)

The Earnings-21 locked-decoder reanalysis was specified before the re-decode and used the test calls already evaluated in v1. Earnings-22 supplied the separate replication corpus.

- **Confirmatory, Earnings-21.** Under the locked silence-segmented decoder, H1 passes the preregistered call-only rule, while the two-level interval includes zero. H2 and H3 are unsupported. H4 passes only at 10 real clips under the call-only rule. The 10-clip result depends on the decoder, its two-level interval includes zero, and H4 is unsupported overall. [Locked-decoder analysis](results/v2_bootstrap_sil/analysis_two_level.json)
- **Confirmatory, Earnings-22.** The arm D matching check failed twice, so the synthetic-dependent replication tests were not run. The B-only replication did not support E22-H1 under the locked decoder. [Gate attempt 1](results/earnings22/corpus_report_attempt1.json) · [Gate attempt 2](results/earnings22/corpus_report_attempt2.json) · [B-only analysis](results/earnings22/analysis/analysis_earnings22.json)
- **Post hoc.** Dropping the flagged Earnings-21 clips changes the two-level H1 verdict. [Sensitivity analysis](results/v2_bootstrap_sil_dropflagged/analysis_two_level.json)
- **Exploratory.** A fixed compression-ratio fallback reverses the Earnings-22 H1 verdict and barely acts on Earnings-21. The cause of the looping remains unknown. [Earnings-22 fallback](results/v2_exploratory_fallback/analysis_earnings22/analysis_earnings22.json) · [Earnings-21 fallback](results/v2_exploratory_fallback/analysis_earnings21/analysis_earnings22.json) · [Looping analysis](results/v2_exploratory_looping/describe_looping.json)
- **Historical v1.** The original decoder supported H2 and found no qualifying H4 contrast. The locked-decoder analysis supersedes those verdicts for current reporting. [v1 results](https://github.com/kartikmunjal/whisper-domain-adaptation/blob/synth2real-v1/synth2real/RESULTS.md)

The [v2 final summary](RESULTS.md#v2-final-summary-written-2026-12-12) records the decision rules, intervals and limitations. For offline regeneration from saved outputs, see [R0-001](../docs/audits/R0-001.md#verification).

## Files

| Path | What it is |
|---|---|
| `PLAN.md` | The preregistration: hypotheses, arms, splits, metrics, statistics, decision rules, gates, stop rules. Locked on 2026-12-08, with dated amendments. |
| `RESULTS.md` | Phase results, v2 analyses and a final summary. The report cites the saved artifacts and generating scripts. |
| `slice_eval/` | The evaluator (section "Evaluator" below). |
| `data_prep/build_turns.py` | Builds the turn table and the call-disjoint split from the pinned public Earnings-21 files. No audio needed. |
| `data_prep/cut_clips.py` | Cuts clip audio and writes a manifest. |
| `data/earnings21/` | `turns.parquet`, `splits.json`, manifests. Audio and the download cache are not committed. |
| `data/earnings22/` | v2 replication: `turns.parquet`, `splits.json`, manifests, `lock.json`. Audio and the download cache are not committed. |
| `results/v2_*`, `results/earnings22/` | v2 decodes (transcripts only), analyses and the Earnings-22 D-gate reports. |
| `configs/` | Metric config and the domain-term list (a copy, with its hash recorded). |
| `scripts/` | Training and decoding launchers, offline analysis and report writers. |
| `tests/` | Unit tests and a command-line test on a foreign manifest. |

## Future work

- **Causal test of adapter looping.** The real-only adapters loop on Earnings-22 and rarely on Earnings-21, and the cause is
  not established (`RESULTS.md`, "v2 final summary"). The planned test holds the text, the clip count and the seeds fixed and
  varies one factor at a time: the duration distribution of the training clips (including clips over 30 s), whether short
  disfluent turns are in the training set, and the training length. Loops would be counted with the same 1.6 times
  reference-length flag, with and without the compression-ratio guard, on both corpora. Not started; it needs new training
  runs and a new preregistration.

## Evaluator

One command scores a model (or adapter) on any manifest and prints overall,
domain-term, common-speech and per-slice WER, with call-clustered paired
bootstrap intervals against a reference system.

```
python -m synth2real.slice_eval \
  --manifest my_manifest.parquet --audio-root my_audio_dir \
  --config my_metrics.yaml \
  --model openai/whisper-small --adapter run/seed_11/adapter --adapter run/seed_22/adapter \
  --reference-model openai/whisper-small \
  --out report.json
```

Manifest: a parquet, csv or jsonl table with an id, an audio path and a reference
text; a call (or session, or speaker) column enables clustered intervals. Column
names, the domain vocabulary, slice features and band definitions, and bootstrap
settings are set in the YAML config, so another group's manifest needs a config
file and no code edits. Slice features that the manifest lacks (silence fraction,
active-frame SNR, duration) are computed from the audio; speaking rate is
reference words per second.

Details that matter when reading a number:

- Repeating `--adapter` treats the adapters as trials of one system (seeds). Per-clip
  error counts are averaged over them before resampling, and per-trial WERs are printed.
- Intervals resample calls with replacement (all turns of a drawn call come along).
  Paired intervals use the same drawn calls for both systems. Without a call column
  it falls back to resampling clips and says so in the header.
- `low-n` is a display flag for slices with few clips or calls. It never gates anything.
- `--predictions FILE` and `--reference-predictions FILE` score saved predictions
  (JSON map, list of `{id, hypothesis}`, a results file with `predictions`, or JSON
  lines), with no model or GPU needed.
- Predictions are cached under `--cache-dir`, keyed by model, adapter file hashes,
  manifest content fingerprint and decoding settings.
- The report JSON records the manifest fingerprint (independent of row order), the
  config hash, the vocabulary hash, adapter file hashes and the git commit.

Tests: `python -m pytest synth2real/tests`.

## Data and licence notes

This section records what the licence texts say and what follows for this project.
It is a working note, not legal advice, and it has not been reviewed by a lawyer.
Texts were read on 2026-12-08.

**Earnings-21.** Two statements exist.

- The Hugging Face dataset card for `Revai/earnings21` declares `license: cc-by-sa-4.0`
  for the dataset (audio and formatted transcripts), at the revision used here.
- The Rev `speech-datasets` repository states, in `earnings21/LICENSE.md`: "The
  transcripts and associated text files that are used for alignment in this directory
  are licensed under a Creative Commons Attribution-ShareAlike 4.0 International
  license." It does not mention the audio separately.

The recordings are public-company earnings calls. Neither text addresses any rights
the companies or the speakers may hold in the original recordings. Status: not
verifiable from the files.

Working position under CC BY-SA 4.0:

| Item | Position |
|---|---|
| Turn table, split definitions, call IDs, partition labels | May be published, with attribution to Rev and the Earnings-21 paper, a note that it was changed, and the CC BY-SA 4.0 licence on the derived files. |
| Manifests (contain reference transcripts) | Same as above. These are derived from the licensed transcripts. |
| Cut audio clips (derived audio) | An adaptation of the licensed audio. May be published only under CC BY-SA 4.0 with attribution and change notice, and kept apart from MIT-licensed code. Not published (owner decision, 2026-12-10); the clips are regenerated by `data_prep/cut_clips.py`. |
| Result files containing reference text or model hypotheses | Hypotheses are model outputs, but the references inside them are licensed text. Publish with the same attribution, or publish metrics only. |
| Metrics, intervals, aggregate statistics | No licence constraint identified. |
| LoRA adapters trained on Earnings-21 audio | Not published (owner decision, 2026-12-10). Whether model weights are an "adaptation" under CC BY-SA 4.0 is not settled by the licence text. |
| This repository's code | MIT, as before. CC BY-SA obligations apply to the data files, not to the code. |

**Publication decision (owner, 2026-12-10): transcripts and manifests only.** The repository publishes the turn table,
split definitions, manifests (which contain Earnings-21 reference transcripts), the Phase 0 prediction files
(model hypotheses on Earnings-21 turns), and metric files, all under the attribution below. It publishes no audio
(neither cut Earnings-21 clips nor Edge-TTS audio) and no adapters or checkpoints. No `corti/med-dictate` audio or
transcripts are published.

**Attribution (CC BY-SA 4.0).** The Earnings-21 data files in `data/earnings21/` and the manifests derived from
them are adapted from Earnings-21, created by Rev.com: Del Rio et al., "Earnings-21: A Practical Benchmark for ASR in
the Wild", Interspeech 2021, released under CC BY-SA 4.0
(<https://creativecommons.org/licenses/by-sa/4.0/>). Changes: turns were cut from the calls and filtered, partitioned
by call, capped per call and given new identifiers; text is unmodified except where a manifest column says otherwise.
Those derived data files are licensed under CC BY-SA 4.0. The code in this repository stays under its own licence.

**Edge-TTS audio.** Generated through Microsoft's service. Its terms for
redistribution of outputs have not been reviewed for this project, so synthetic audio
is not published; text, generator code and seeds are, so it can be regenerated.

**`corti/med-dictate`** (out-of-domain check). The repository's loader records its
licence as "Corti ASR Evaluation Dataset Licence". Evaluation use only; audio and
transcripts are not republished.

**Earnings-22 (v2).** The Rev `speech-datasets` repository states CC BY-SA 4.0 for `earnings22/LICENSE.md` at the pinned
revision (read from the files; not legal advice). The same position applies as for Earnings-21: `data/earnings22/` turn
tables, split definitions and manifests, and the per-clip hypotheses under `results/`, are derived from the licensed
transcripts and published with attribution under CC BY-SA 4.0; no Earnings-22 audio and no adapters are published. Terms
for the audio itself are not verifiable from the files. Attribution: Del Rio et al., "Earnings-22: A Practical Benchmark
for Accents in the Wild" (2022), Rev.com.

Required attribution for Earnings-21: Rev.com, "Earnings-21: A Practical Benchmark
for ASR in the Wild" (Del Rio et al., Interspeech 2021), CC BY-SA 4.0.
