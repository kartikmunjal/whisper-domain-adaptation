# synth2real preregistration

**Status: LOCKED on 2026-12-08.**
**Locked on: 2026-12-08** (the project owner delegated the three open decisions to the author on this date; see section 13)

Drafted 2026-12-08. Anything marked **TODO(owner)** is a decision that belongs to the project owner, not to the author of this draft.

This file is meant to be read on its own. Section 12 lists every artifact that supports a statement below.

---

## 1. Question and hypotheses

**Question.** With a small amount of real in-domain speech, can synthetic speech that is matched to real recordings make a Whisper-small LoRA adapter beat one trained on the real clips alone, on calls it has never seen?

| ID | Hypothesis | Primary contrast (paired, held-out calls) | Expected sign |
|---|---|---|---|
| H1 | Data efficiency: real-only adapters improve smoothly as real clips increase (10, 25, 50, 100). | WER(B at 100) minus WER(B at 10), overall | negative |
| H2 | Matched pauses: synthesis with pause lengths sampled from the real silence distribution removes the naive-synthetic regression. | WER(D) minus WER(C2), overall (C2 is defined in section 4) | negative |
| H3 | Learned selection: keeping the synthetic clips a real-vs-synthetic classifier scores as most real-looking beats keeping all of them. | WER(E) minus WER(E0), overall (E0 is a random subset of equal size) | negative |
| H4 | Mixture beats real-only at budgets of 50 clips or fewer, without hurting common speech. | WER(F at N) minus WER(B at N), overall, for N in {10, 25, 50} | negative |

"Smoothly" in H1 is made operational in section 7. A hypothesis is supported only if its decision rule in section 7 is met; otherwise it is reported as not supported, with the same detail as a support.

## 2. Evidence status of the starting point

All items below are in this repository and were checked before drafting. Evidence status uses four labels: *measured here* (an artifact in this repo regenerates it), *source-reported*, *owner-declared*, *not verified*.

- Whisper-small LoRA adapters trained on Edge-TTS financial speech scored 11.47% mean WER on 20 real Earnings-21 clips versus 10.55% for frozen Whisper-small (`experiments/results/earnings21/summary.md`). Measured here.
- The common-speech slice of that study shows 22.34% for every one of the five seeds, with the same 23 introduced deletions in each. Re-reading the per-clip predictions (`experiments/results/earnings21/seed_*/finetuned.json`) shows that clip `a7d792884020a012` (5.7 s, 20 reference words) is transcribed as 2 words by all five adapters and as 24 words by the frozen model. The earlier "stable common-speech regression" therefore rests on one clip. Measured here, from existing artifacts.
- The silence-fraction mismatch (Cliff's delta -0.510, synthetic mean 0.245, real mean 0.149) is a descriptive difference between the synthetic training manifest and the same 20 clips (`experiments/results/earnings21/REGRESSION_DIAGNOSIS.md`). It is an association, not a demonstrated cause. Whether it drives the regression is what Phases 0 and 2 test.
- Post-hoc silence augmentation did not help (`experiments/results/earnings21_augmented/comparison.md`). Measured here.
- The existing bootstrap resamples clips. This study has several clips per call, so it resamples calls (section 6).

## 3. Data

**Source.** Earnings-21 (Rev; Hugging Face mirror `Revai/earnings21` at revision `33b26fbc8bb1e1ab1815d89867c65f13ffdb7422`; references from `revdotcom/speech-datasets` at revision `c05ab6fd8b4b627d123c922a22a39e993dd37635`). 44 calls, 44 different companies, 39.26 hours (`synth2real/data/earnings21/_source_cache/file-metadata.csv`, retrieved by `synth2real/data_prep/build_turns.py`). Licence: CC BY-SA 4.0 (see README.md for what that permits).

**Unit.** A *turn* is a complete speaker turn: a maximal run of tokens by one speaker in the `.nlp` reference, matched to the corresponding run of segments in the `.rttm` file. The `.nlp` files carry no word timestamps, so turn boundaries are the only timing available. A turn is eligible if it lasts 5 to 300 seconds and has at least 8 words.

**Alignment rule.** A call is used only if its `.nlp` and `.rttm` speaker-run sequences are identical. 26 of 44 calls pass; 18 do not and are excluded, not repaired (`synth2real/data/earnings21/splits.json`, key `unaligned_calls_excluded`). Repairing them would require a new aligner and would put label noise into the references. Excluding them is a loss of data and is stated as a limitation.

**Partitions (call-disjoint, rule fixed before any model was run).** Calls are shuffled with seed 20261208. Calls fill the train pool until it holds at least 200 turns of 30 seconds or less (twice the largest budget, so different seeds draw different clips). The next 4 calls are dev. All remaining calls are test. Counts from `splits.json`:

| Partition | Calls | Turns 5-300 s | Turns 5-30 s | Domain-term turns (5-300 s / 5-30 s) | Hours (5-300 s) |
|---|---:|---:|---:|---:|---:|
| train pool | 11 | 441 | 216 | 22 / 4 | 5.709 |
| dev | 4 | 133 | 71 | 5 / 2 | 1.607 |
| test | 11 | 412 | 196 | 21 / 5 | 5.385 |

Each call is in exactly one partition and each call is a different company, so no company is in two partitions. Speaker identity across calls is not recorded in the source, so a person speaking on two calls cannot be excluded. Status: not verifiable.

**Roles.**

- *Train pool*: source of real training clips (turns of 30 s or less, because Whisper's window is 30 s) and of text and acoustic statistics for synthesis.
- *Dev*: used only for the choices named in section 8 (step-count calibration, choice between arms D and E for arm F). Never for the final claims.
- *Test*: sealed. Not opened until this plan is locked and Phase 3 is complete. A test-exposure log is kept in RESULTS.md.
- Phase 0 evaluates arms A and C on train-pool and dev calls only, so test stays sealed.

**Evaluation turns.** For every evaluated call, all turns containing a domain term are kept, plus a seeded sample of the remaining turns up to 25 turns per call (seed 20261208). Turns of 5 to 300 s are decoded in 30 s chunks with a 5 s stride, as in the earlier study, identically for every arm.

**Domain terms.** The 45-term list in `synth2real/configs/financial_terms.txt` (sha256 `27678f147dbbf03e76e27cdc8a94afb03436b6f51320d92c7747dd0a5b0cc3ba`, a copy of the list the earlier study used). A turn is a *domain* turn if its reference contains any term as whole words, otherwise it is a *common-speech* control turn. Matching uses reference text only.

**Known data limit.** Domain turns are rare: 21 in the whole test partition (5 of them 30 s or shorter). Domain-term WER is therefore reported with its interval and a low-n flag, and is never the primary metric for any hypothesis.

**Real training budgets.** For each seed, the train-pool turns of 30 s or less are ordered by a seeded permutation; budget N takes the first N, so budgets are nested within a seed (10 within 25 within 50 within 100). Seeds: 11, 22, 33, 44, 55.

**Synthetic data.**

- Voices: the repository's Edge-TTS catalog. It has 12 voices, not 14 as an older docstring says (`src/whisper_adapt/data/financial.py`). Train/validation/test voice sets follow the existing split (8/2/2).
- Arm C reuses the repository's existing template corpus, regenerated by `scripts/prepare_financial_research_data.py`, so that it reproduces the known regression.
- Arms C2, D, E, E0 and F use text drawn only from train-pool calls (sentences from train-pool turns). No dev or test text is used for synthesis.
- Synthetic corpus size K equals the training-split size of the regenerated arm-C corpus (reported in RESULTS.md), so that sizes match across C, C2 and D.
- Edge-TTS output is not redistributed (README.md).

## 4. Arms

| Arm | Training data | Role |
|---|---|---|
| A | none (frozen Whisper-small) | floor |
| B(N) | N real train-pool clips, N in {10, 25, 50, 100} | H1; baseline for H4 |
| C | existing naive template synthetic corpus | reproduces the known regression |
| **C2** | naive synthetic speech (no pause control) of the same sentences as D, same K | **added by this draft**: isolates the pause effect for H2, because C and D differ in text as well as pauses |
| D | pause-matched synthetic, K clips, pause statistics from the full train pool | H2 |
| E | D filtered to the top 50% by classifier score | H3 |
| **E0** | random 50% of D (same size as E, seeded) | **added by this draft**: separates "better clips" from "fewer clips" for H3 |
| F(N) | N real clips plus the synthetic arm chosen on dev (D or E), N in {10, 25, 50} | H4 |

C2 and E0 are additions to the arm list in the project brief. They are needed for the contrasts to mean what H2 and H3 say. Both are kept (owner delegated the decision, 2026-12-08).

**Fairness rule for F.** In arm F(N), the pause statistics and the classifier are fitted using only the same N real clips that F trains on, never the full train pool. Otherwise F would see more real speech than B(N). Arms D and E use the full train pool for statistics (distribution access only, no real audio-text pairs in training), which is stated as a difference in access.

**Pause matching (arm D).** Real pauses are measured on train-pool audio as runs of at least 100 ms of frames more than 40 dB below the clip peak (frame definition as in `slice_eval/features.py`). Synthetic sentences are split at clause punctuation, each piece is synthesised separately, and pieces are joined with silence whose length is sampled from the real interior-pause distribution; leading and trailing silence are sampled from the real distribution too. Pauses are filled with noise at the real median pause level rather than digital zeros. This filling choice is made now, before any result, and is not ablated unless Phase 2 is a null.
Matching check, run before training D: |Cliff's delta| of silence fraction between the D corpus and the train-pool real clips must be below 0.147 (the conventional "negligible" bound). If it is not, D is not trained and the generator is revised and re-checked, with the revision logged.

**Classifier (arm E).** Logistic regression on acoustic descriptors (silence fraction, active-frame SNR, spectral centroid, spectral tilt, voiced fraction, RMS level, pitch median and range), real train-pool clips versus synthetic clips, scored as P(real). Real-class scores are produced by call-grouped cross-validation. Keep share: 50%, fixed now. Nothing about the classifier is tuned on test.

## 5. Training recipe

The LoRA configuration is the repository's existing one (`configs/financial_finetune.yaml`): rank 32, alpha 64, dropout 0.05, targets `q_proj k_proj v_proj out_proj fc1 fc2`, learning rate 5e-5, fp16, micro-batch 2 with 16 accumulation steps (effective batch 32), warmup 5, 5 epochs, early stopping patience 5 on a synthetic validation set. Arms C, C2, D, E, E0 use it unchanged.

**One flagged deviation, for arms with real clips (B, F).** With an effective batch of 32 and 5 epochs, N = 10 gives 5 optimizer steps in total, so the H1 curve would mostly measure how many steps were taken. For B and F the schedule is therefore defined in optimizer steps with effective batch 8. The step count is chosen once, on the dev partition, from the grid {50, 100, 200, 400}, using B at N = 50 and seed 11, then fixed for all B and F runs. The deviation and grid are approved (owner delegated the decision, 2026-12-08). Choosing it uses dev only and is recorded in RESULTS.md.

Single GPU (RTX 3070, 8 GB), launched with the repository's `scripts/run_finetune.py` pattern. A Colab GPU may be used for overflow; any run on a different GPU is labelled with its device in the provenance file.

## 6. Metrics and slices

Implemented by `synth2real/slice_eval` (one command, section 11). Per system and per slice it reports corpus WER (errors over reference words, normalisation as in `slice_eval/wer.py`), and for every comparison the paired difference with a bootstrap interval.

- **Overall** WER: the primary metric for H1 to H4.
- **Domain-term** WER and **common-speech control** WER (definitions in section 3).
- **Slices:** silence fraction, speaking rate (reference words per second of clip), SNR band (active-frame SNR as in Amendment 2 of `REAL_FINANCIAL_AUDIO_PLAN.md`), each in three bands. For confirmatory runs the band edges are the terciles of the train-pool turns' feature values, stored in the split artifacts. They are never computed from test results.
- Slice results are exploratory. They are reported with intervals and a low-n flag, with no multiplicity correction, and are never used to select a model.

## 7. Statistics and decision rules

- **Unit of resampling:** the call. Calls are drawn with replacement, every evaluated turn of a drawn call comes along, and WER is recomputed from summed errors and summed reference words. Paired comparisons use the same drawn calls for both systems.
- **Seeds:** five. Per-clip error counts are averaged over the seeds of an arm before resampling, so the interval reflects sampling of calls given those five trained adapters. Per-seed overall WERs and per-seed differences are reported next to every contrast. Seed-to-seed variation is therefore described but not folded into the interval, which is a stated limitation.
- **Resamples:** 10,000, fixed seed 20261208, 95% intervals.
- **Family and correction:** six primary tests: H1, H2, H3 and H4 at N = 10, 25 and 50. Holm step-down at family-wise alpha 0.05. The Holm-adjusted interval for a test with step-down multiplier k (k = 6 for the smallest p-value, down to 1) is the bootstrap interval at level 1 - 0.05/k. A test is significant when its adjusted interval excludes zero, which is equivalent to adjusted p below 0.05.
- **Effect sizes:** every primary contrast reports the difference in WER percentage points with its interval, and the relative change.

**Decision rules.**

- **H1** supported if the Holm-adjusted interval for WER(B at 100) minus WER(B at 10) excludes zero on the negative side **and** the point estimates fall at every step 10 to 25 to 50 to 100. The curve is called *flat* if the interval for WER(B at 100) minus WER(A) includes zero.
- **H2** supported if the adjusted interval for D minus C2 excludes zero on the negative side. Also reported, not decisive: D minus A and D minus C.
- **H3** supported if the adjusted interval for E minus E0 excludes zero on the negative side. Also reported: E minus D.
- **H4** supported at budget N (N = 10, 25, 50) if the adjusted interval for F(N) minus B(N) excludes zero on the negative side **and** the common-speech control is non-inferior: the upper bound of the 95% paired interval for common-speech WER of F(N) minus B(N) is at most M percentage points, with M below. H4 is supported overall if it is supported at every N tested; otherwise the budgets where it holds and fails are reported separately.
- **M, the common-speech margin: 1.0 percentage points.** Reasoning: the Phase 0 paired common-speech interval for C minus A had a half-width of 0.70 pp on 15 calls and will be wider on 11 test calls, so a smaller M could pass only if F were truly better than B on common speech.

## 8. Choices made on dev only

1. The step count for B and F (section 5).
2. The synthetic arm used in F: E if E beats D on dev overall WER with a call-clustered paired interval excluding zero; otherwise D.

No other choice may use dev or test results. Thresholds and rules in this file may not be changed after results are seen; a change needs a dated amendment (section 13) and the earlier results stay in the record.

## 9. Out-of-domain check

The best arm (by the section 7 rules) is re-evaluated against frozen Whisper-small on the 24 English medical-dictation clips of `corti/med-dictate` (loader: `scripts/prepare_med_dictate_eval.py`). It is reported even if it regresses. The earlier study's frozen WER for these clips is 24.93% (`README.md`), to be regenerated with `slice_eval`.

## 10. Phases, gates and stop rules

A failed gate is a finding. It is written up in the same format as a pass, and no threshold is changed after results are seen.

| Phase | Work | Gate |
|---|---|---|
| 0 | Evaluator, call-disjoint split, this plan, reproduction of the known regression (A versus C) on train-pool and dev calls | **G0a:** the interval for C minus A overall WER lies above zero. **G0b:** in the silence-fraction slice, the interval for C minus A lies above zero in at least one of the three bands, and all three bands are reported. Test calls are not used. |
| 1 | Arm B at 10/25/50/100 | Stop rule: if the curve is flat (section 7), real data is not the bottleneck; stop and report. |
| 2 | Arms C2 and D; matching check | Stop rule: if D minus C2 does not exclude zero, continue only if the slice results point to another driver; otherwise write up the null. |
| 3 | Arms E0 and E; dev choice for F | Report H3 either way. |
| 4 | Arm F, then the sealed test evaluation of all arms, Holm, out-of-domain check | Final write-up, including all negative results. |

Each phase ends with a stop for owner sign-off.

## 11. Evaluator command

```
python -m synth2real.slice_eval \
  --manifest MANIFEST.parquet --audio-root DIR \
  --config synth2real/configs/metrics_earnings21.yaml \
  --model openai/whisper-small --adapter ADAPTER_DIR [--adapter ...] \
  --reference-model openai/whisper-small \
  --out report.json
```

It also scores saved predictions (`--predictions`, `--reference-predictions`), so every number in RESULTS.md regenerates from committed prediction files without a GPU.

## 12. Artifacts and regeneration

- Split and turn table: `synth2real/data/earnings21/splits.json`, `turns.parquet` from `synth2real/data_prep/build_turns.py`.
- Clips and manifests: `synth2real/data_prep/cut_clips.py` (audio is not committed).
- Evaluator and tests: `synth2real/slice_eval`, `synth2real/tests`.
- Each result JSON records the manifest fingerprint (a content hash independent of row order), the metric-config hash, the vocabulary hash, adapter file hashes and the git commit.

## 13. Amendment log

- 2026-12-08, at lock: M set to 1.0 pp; C2 and E0 kept; step-based schedule (effective batch 8, grid {50, 100, 200, 400}) approved. These three were delegated to the author by the owner ("proceed with your best decisions"), not chosen by the owner personally. No arm B to F result existed at this point.
- 2026-12-08, before lock and before any arm B to F run: the H4 common-speech condition was reworded from a point-estimate comparison to the non-inferiority form above (upper interval bound at most M). Reason: Phase 0 showed the paired common-speech interval alone has a half-width near 0.7 pp on 15 calls, so a point-estimate rule would be decided by noise.

- 2026-12-08, after lock, before any arm B result: Phase 1 scores arm B on the dev partition (4 calls, 83 turns, `data/earnings21/dev_manifest.parquet`), because the train pool is the training source and test is sealed. The Phase 1 flatness stop rule is applied to dev numbers and is provisional; the H1 test in section 7 is computed on the sealed test partition in Phase 4 from the same adapters. This names the evaluation partition for a rule already in the plan; no threshold changes. Dev has 4 calls, so Phase 1 intervals are wide.

- 2026-12-08, after lock, before any arm D result: Phase 2 scores C2 and D on dev, not on train-pool calls, because their text comes from train-pool turns and scoring on those turns would test on training text. Same rule as the Phase 1 entry: names the partition, changes no threshold.
- 2026-12-08, matching check, attempt 1 (`results/phase2/corpus_report_attempt1.json`): |Cliff's delta| of silence fraction, D versus real, was 0.160, above the 0.147 limit, so D was not trained. C2 had delta +0.66 (median silence fraction 0.236 against 0.122 for real), so naive synthesis has more silence than real speech here, not less. Cause found in the generator: leading and trailing silence were drawn only from real clips that have one, which overstates edge silence on short clips. Revision 1 counts clips with no edge silence as zero. The 0.147 limit is unchanged. If attempt 2 also fails, the result is reported to the owner and the generator is not tuned further without sign-off.

- 2026-12-09, before any arm F run and before the test partition is opened (owner approved moving to Phase 4 after the Phase 3 report). Specifications the plan left open, fixed now:
  1. Arm F uses D (Phase 3 rule: E did not beat D on dev with an interval excluding zero).
  2. F(N) training set: the same N real clips as B(N) for that seed, plus the 294 D training sentences. D is re-assembled per (N, seed) from the cached Edge-TTS pieces with pause statistics, noise level and edge silence taken from only those N real clips (fairness rule, section 4). Text, voices and pieces are identical to D; only the pause draws and noise level differ. The silence-matching statistic against the N real clips is reported for each F corpus and does not gate training, because the gate in section 4 applies to arm D.
  3. F schedule: the fixed 100 optimizer steps at effective batch 8 from section 5, with each run's 800 training examples split 50% real (the N clips, cycled in a seeded order) and 50% synthetic (seeded order over the 294 clips). Real exposure is therefore half of B's at the same step count. This is a design limit that favours B; it is stated here and in RESULTS.md and was chosen before seeing any F result.
  4. Sealed-test systems: A, B(10, 25, 50, 100), C, C2, D, E, E0 and F(10, 25, 50), five seeds each, decoded identically (greedy, 30 s chunks, 5 s stride, fp16).
  5. Holm ordering: the six primary tests are ranked by two-sided bootstrap p-value (10,000 resamples over test calls), smallest first; ties broken by larger absolute estimate. Adjusted intervals use level 1 - 0.05/k as in section 7.
  6. Test evaluation set: all domain turns plus a seeded sample to 25 turns per call (same rule as dev), turns of 5 to 300 s.

- 2026-12-10, after the six primary test reports exist and before the out-of-domain check is run: section 9 says "the best arm (by the section 7 rules)", which is ambiguous. Reading fixed now: the out-of-domain check is run on three arms, each five seeds against frozen Whisper-small: B(100) (lowest test overall WER), F(50) (the best real-plus-synthetic arm) and D (the best synthetic-only arm by test overall WER versus frozen). All three are reported whatever the outcome. Script: `scripts/run_ood.py`.

- 2026-12-10, Phase 0 gate, recorded after the fact for plainness (nothing below changes a threshold or a result). The brief required the Phase 0 gate to pass only if the regression reproduced and the silence slice showed it. The written gates were G0a (overall C minus A interval above zero) and G0b (interval above zero in at least one silence band, all three bands reported). Both were met: G0a at +0.78 pp [+0.27, +1.44], G0b through the middle band only (+0.62 pp [+0.12, +1.20]). The silence-fraction slice did not single out silence: the effect is positive in all three silence bands and in every speaking-rate and SNR band, and the largest silence point estimate sits in the lowest-silence band, whose interval crosses zero. G0b was therefore a weaker test than the brief intended. It was passed by its written rule, the Phase 0 handback said so in these terms, and work continued to Phase 1 on the owner's go-ahead of 2026-12-08. The earlier silence diagnosis is superseded in part (see the next entry); it is an association, not a demonstrated cause.
- 2026-12-10, supersession of the section 2 starting point. The earlier 20-clip study's claims of a "stable common-speech regression" and of an interval excluding zero are superseded by the results in `RESULTS.md` (one clip carries the common-speech figure; the interval resamples trials, not calls). The older documents were marked superseded and kept: the top-level `README.md`, `experiments/results/earnings21/REGRESSION_DIAGNOSIS.md`, `experiments/results/earnings21/summary.md`, and an appended note in `REAL_FINANCIAL_AUDIO_PLAN.md`. Section 2 above is left as written.
- 2026-12-10, publication scope (owner decision): transcripts and manifests may be published with CC BY-SA 4.0 attribution to Earnings-21. No adapters and no audio (Earnings-21 clips or Edge-TTS audio) are published.
- 2026-12-10, owner decisions on the final report: H2 is left flagged as suggestive with no further compute; the headline stays the null result for H4.
- 2026-12-10, **H4 sensitivity analysis, specified before any run.** This is a sensitivity analysis on a test partition that is already open and has been analysed; it is not confirmatory, it does not enter the Holm family of section 7, and it does not change the headline or the primary table whichever way it comes out. Motivation: in the primary F arm, real clips get half the exposure B gets at 100 steps (400 against 800 real examples), a design that favours B (entry of 2026-12-09, item 3).
  1. *Arm F_m(N), N in {10, 25, 50}, seeds 11, 22, 33, 44, 55.* Same N real clips as B(N) and F(N) for that seed. Same per-(N, seed) pause-matched synthetic corpus as F(N) (`data/synthetic/F/n{N}_seed{S}/synthetic_manifest.parquet`, already built; nothing regenerated). Same LoRA configuration, learning rate 5e-5, warmup 5, fp16, effective batch 8 (micro-batch 2, accumulation 4).
  2. *Schedule:* 200 optimizer steps (the only change from F), 1,600 examples per run, split 50% real and 50% synthetic: 800 real examples (the N clips cycled in a seeded order), which equals the real exposure of B(N) at 100 steps, and 800 synthetic examples (seeded order over the 294 clips). Launcher: `scripts/run_sensitivity.py`; trainer: `scripts/train_real.py --steps 200 --synthetic-share 0.5`.
  3. *Known confounds, stated now:* total steps and synthetic exposure both double relative to F, and the dev calibration found B at N=50 worse at 200 steps than at 100 (14.00% against 12.95%), so F_m may be over-trained relative to B. The step count of 200 is not tuned and no other value is tried.
  4. *Decoding:* the test manifest of section 13 (2026-12-09), the same decoding settings as every other arm, five adapters per N, predictions cached.
  5. *Analysis (`scripts/analyze_sensitivity.py`):* paired call-clustered bootstrap, 10,000 resamples, the primary bootstrap seed. Contrasts: F_m(N) minus B(N) overall (the sensitivity version of H4), and F_m(N) minus F(N). For F_m(N) minus B(N) at N = 10, 25, 50, report the unadjusted 95% interval and a Holm-adjusted interval over a separate family of those three tests (adjusted level 1 - 0.05/k by the same step-down rule), and the common-speech non-inferiority condition with M = 1.0 pp. Every number is reported.
  6. *Reading rule fixed now:* whichever way it comes out, it is reported as a sensitivity analysis; a result in either direction does not turn H4 into a supported hypothesis.
- 2026-12-10, v2 preregistration (owner decisions on the 2026-12-10 report). Written before any v2 decoding or training. v1 results are not changed and stay in RESULTS.md as they are; v2 goes in a separate RESULTS.md section.
  1. *Duplication flag (locked diagnostic).* A decoded clip is flagged when its hypothesis has more than 1.6 times as many words as its reference. The flagged-clip count per arm and seed is reported beside every contrast, and every contrast is also reported with flagged clips removed (labelled secondary). Primary analyses use all clips.
  2. *Decoder choice, dev only.* Candidates: (a) the v1 decoder (30 s chunks, 5 s stride), as the reference; (b) sequential long-form decoding with timestamps (`generate` on the full turn, no chunk overlap); (c) silence-based segmentation (split each turn at the lowest-energy frame within the last 6 s of each 30 s window, so no segment exceeds 30 s, decode segments independently, concatenate). Dev decodes: arms A, B(100), C2, D, seeds 11 to 55 where the arm has seeds, on the dev evaluation turns defined in section 3. Selection rule, fixed now: (i) drop any candidate whose frozen-model (arm A) dev WER exceeds that of (a) by more than 1.0 pp, which guards against a decoder that avoids duplication by dropping speech; (ii) among the rest, choose the one with the fewest flagged clips summed over all dev decodes; (iii) if flagged counts tie, choose the lower mean dev WER over those decodes; (iv) if mean dev WER differs by less than 0.1 pp, choose (c), then (b), then (a). If every challenger is dropped by (i), (a) stays and v2 re-decoding is not done. The choice is locked in this file with the dev table before any test decode. Test turns are not decoded by any candidate before the lock.
  3. *Re-decode.* After the lock, every Earnings-21 arm on test is re-decoded with the chosen decoder, with no retraining and the same adapters. The v1 numbers remain reported next to the v2 numbers. Primary contrasts, Holm family, M = 1.0 pp, and the decision rules of section 7 are unchanged.
  4. *Two-level bootstrap.* Reported next to, and not replacing, the call-only intervals. Each of the 10,000 resamples draws calls with replacement, then for each arm independently draws its five seeds with replacement, averages per-clip error counts over the drawn seeds, and recomputes WER from summed errors and words. Same bootstrap seed as section 7. Applies to every primary contrast, with the same Holm levels.
  5. *Company grouping.* Checked against `file-metadata.csv`: the 44 Earnings-21 calls come from 44 distinct companies, and `splits.json` puts each call in exactly one partition, so no company is on both sides. Speaker identity across companies is not recorded; a person who spoke for two companies cannot be ruled out. Status: Not verifiable. The Earnings-22 split groups by ticker.
  6. *Earnings-22 replication (approved, not started).* Follows `PLAN_EARNINGS22_DRAFT.md` with: coverage threshold 0.95, ticker-grouped split, the decoder locked in item 2, H2 (D minus C2) and matched-exposure H4 (F_m(N) minus B(N), N = 10, 25, 50), the 40-adapter run (B 15, F_m 15, C2 5, D 5), the win criterion and M = 1.0 pp unchanged, Holm over four tests, run on the RTX 3070. It starts only after the owner has seen the decoder choice and the re-decoded Earnings-21 numbers.
  7. *Release.* Transcripts, manifests and WER tables only. No Earnings-22 audio.
- 2026-12-10, decoder lock (v2 item 2 applied). The dev decodes (83 clips, 16 systems per decoder, `results/v2_decoder_dev/`, rule applied by `scripts/select_decoder.py`) gave: v1 mean dev WER 14.56%, 11 flagged clips; seq 15.23%, 15 flagged; sil 15.56%, 15 flagged. No candidate was dropped by rule (i). Rule (ii) selects the fewest flagged clips, so **v1 (30 s chunks, 5 s stride) is locked as the decoder.** The v2 re-decode of Earnings-21 test would therefore reproduce the v1 decoding and is not run. Observation, not a rule change: all flagged dev clips come from two short clips (17 s and 19 s, 21 and 24 reference words) that are decoded identically by all three decoders, so the dev set contains no long-turn chunk duplication and could not discriminate between decoders on the problem that motivated the comparison. This is reported as a limit of the selection, not corrected after the fact.
- 2026-12-10, v2 amendment 2 (owner decision on the dev blind spot). Written before the second dev check was run. The first dev check (decoder lock entry above) contained no long-turn duplication, so it could not separate the decoders on the problem that motivated v2. Second check: **long train-pool turns.**
  1. *Set.* Train-pool turns with duration above 30 s and at most 300 s and at least 8 words (225 turns, 11 calls, 282 min in `turns.parquet`). Per call, a seeded permutation (seed 20261210) takes up to 10 turns. Cut by `data_prep/cut_clips.py --selection long_trainpool`, manifest `long_trainpool_manifest.parquet`. No dev-only, test, or Earnings-22 turn is used.
  2. *Why these turns are usable.* Adapters were trained on train-pool turns of 30 s or less only (section 3), so these long turns were never training examples. They come from the same calls as training clips, so speakers and topics overlap with training; absolute WER on them is not an estimate of test WER. They are used only to compare decoders on the same adapters.
  3. *Systems and decoders.* The same 16 systems (A, B(100) x5, C2 x5, D x5) and the same three decoders as the first check, run by `scripts/decode_dev_candidates.py --manifest long_trainpool`.
  4. *Rule.* The selection rule of v2 item 2 is applied unchanged, to the second check alone (`scripts/select_decoder.py --set long_trainpool`). Flag threshold 1.6 unchanged. The first check's result is not pooled with it, and not re-weighed. If the second check selects a decoder other than v1, that decoder replaces v1 as the locked decoder. Every Earnings-21 test arm is then re-decoded with it (same adapters, no retraining), and the results are added to RESULTS.md section v2 beside the v1 numbers. If it selects v1, v1 stays.
  5. *If the check is again uninformative* (no flagged clip under any decoder), the rule still applies as written: the decoder with the lower mean WER within the rule's tie-break order is chosen, and the lack of any duplication is reported as a limit.
- 2026-12-11, decoder lock revised (v2 amendment 2 applied). Second dev check on 100 long train-pool turns (11 calls, 2.19 h; `results/v2_decoder_long_trainpool/`, rule applied by `scripts/select_decoder.py --set long_trainpool`): v1 mean WER 14.67%, 6 flagged clips; seq 12.63%, 0 flagged; sil 12.41%, 0 flagged. No candidate was dropped by rule (i). Rule (ii) removes v1; (iii) is a tie on flagged clips (0 and 0) so the lower mean WER wins, and sil and seq differ by 0.22 pp, which is above the 0.1 pp equivalence band of rule (iv), so **sil (silence-based segmentation) is locked as the decoder.** The 2026-12-10 first-check result (v1) is superseded by this second check as the amendment specified; it is kept in RESULTS.md. Next: every Earnings-21 test arm is re-decoded with sil, same adapters, no retraining, and reported in RESULTS.md section v2 beside the v1 numbers. The Earnings-22 replication uses sil.
- 2026-12-11, Earnings-22 split lock (v2 item 7, data preparation only). Done on CPU before any Earnings-22 training or decoding. Source: Rev speech-datasets revision `c05ab6fd8b4b627d123c922a22a39e993dd37635`, `earnings22/transcripts/force_aligned_nlp_references` (CC BY-SA 4.0 for transcripts); audio from the same revision's `earnings22/media` (Git LFS), 34 files, hashes in `data/earnings22/audio_sources.json`. Audio terms are Not verifiable (see PLAN_EARNINGS22_DRAFT.md); no audio is published.
  1. *Usable calls.* Timestamp coverage at least 0.95, non-monotone start fraction at most 0.005, last timestamp at most 5.0 s past file length: 34 of 125 calls, 34 tickers.
  2. *Split.* `data_prep/build_turns_e22.py`, ticker-grouped, seed 20261211, train pool until at least 200 turns of 30 s or less, then 4 dev calls, rest test. No ticker is in more than one partition (0 found). Turn rules as Earnings-21 (5 to 300 s, at least 8 words); evaluation turns are all domain turns plus a seeded sample up to 25 per call.

| Partition | Calls | Tickers | Turns 5-300 s | Turns 5-30 s | Domain turns (5-300 s / 5-30 s) | Hours (5-300 s) |
|---|---:|---:|---:|---:|---:|---:|
| train_pool | 9 | 9 | 382 | 201 | 22 / 5 | 4.898 |
| dev | 4 | 4 | 164 | 86 | 6 / 2 | 2.218 |
| test | 20 | 20 | 659 | 322 | 50 / 10 | 8.68 |

  3. *Evaluation manifests.* Test: 418 clips (50 domain), 6.129 h. Dev: 100 clips. Train-pool short clips: 201. Fingerprints and file hashes are in `data/earnings22/lock.json` (test fingerprint `ec8b849f25006fcca9f60300bd980bd8906e52863ea9e6fad7be8f78bc4a7779`).
  4. *Seal.* Test audio has been cut but not decoded and no model has touched any Earnings-22 clip. Training starts only after the Earnings-21 re-decode finishes (owner instruction, 2026-12-11). The 40-adapter run, the hypotheses, M = 1.0 pp, the Holm family of four, the two-level bootstrap and the locked decoder (sil) are as in the entries above and are not changed by these counts.
  5. *Known limits.* Turn boundaries come from forced-alignment word timestamps; audio-to-text agreement at turn boundaries is Not verifiable without listening. Three of the 34 audio files differ from the metadata length by more than 2 s (4461799: -2.6 s, 4479741: +4.9 s, 4483046: +6.2 s, decoded length minus metadata length); the rule allowed up to 5 s of overrun on the last timestamp, and any drift inside those files is not checkable. The train pool has 201 short turns, just above the 200 fixed in the rule, and 22 domain turns in 382 turns.
- 2026-12-11, corrections to the Earnings-22 split lock (owner checks, before any Earnings-22 training or decoding).
  1. *Call count.* 34 calls qualified by the call-level criteria (coverage, monotonicity, overrun) but the partitions sum to 33 (9 + 4 + 20). The missing call is `4483046` (ticker TTDKY, coverage 0.998), assigned to test by the split rule. Its force-aligned reference has only two speaker labels, so the call is two speaker runs of 519 s and 665 s; both exceed the 300 s turn limit, so it has no eligible turn and contributes no clip to any partition. It is therefore not evaluated. The split is not redone: the call had no short turns and sat in the test slot, so removing it changes no partition's content or any assignment. Correct counts: 34 calls qualify, 33 have eligible turns, test has 20 evaluated calls. The "34" in the lock entry above is the qualifying count. `lock.json` now records this.
  2. *Audio length mismatches over 2 s (decoded length minus metadata length).* `4461799` (GLPEF, -2.6 s): **test**, 71 eligible turns. `4479741` (CHYHY, +4.9 s): train pool. `4483046` (TTDKY, +6.2 s): test, but no eligible turns, so moot. One evaluated test call is affected.
  3. *Preregistered analysis plan for that call.* Primary analysis: all 20 evaluated test calls, unchanged. Preregistered sensitivity analysis: the same contrasts (H2-rep, H4m-rep at N = 10, 25, 50), the same bootstrap and the same Holm levels, recomputed with call `4461799` removed (19 calls). Both are reported, in every case. The primary analysis is not replaced by the sensitivity analysis whichever way they differ. The train-pool call `4479741` is kept in the train pool (a few seconds of possible misalignment in a 4.9 s difference is not checkable and not removed).
  4. *Domain-term WER.* On Earnings-22, as on Earnings-21, domain-term WER is descriptive only. It is reported with its interval and a low-n flag, is not a primary metric, and enters no hypothesis or decision rule. The test set has 50 domain turns (10 of them 30 s or shorter), and the train pool 22.
- 2026-12-11, Earnings-22 arm D matching check, attempt 1 failed; generator revision 2 locked before it was run (owner decision 3). Attempt 1 (`results/earnings22/corpus_report_attempt1.json`): |Cliff's delta| of silence fraction, D versus the 201 real train-pool clips, was 0.359 against the 0.147 limit (median silence fraction 0.135 against 0.074; C2 0.247). D was not trained and nothing downstream was built. Diagnosis (`results/earnings22/d_diagnosis_attempt1.json`, from `data_prep/diagnose_d.py`, which reads existing corpora only and touches no test audio): the interior pauses that the TTS speech already contains, measured with the section 4 frame rule, take 0.49 s per C2 clip, which is 0.075 of the clip and equal to the real clips' whole silence fraction (0.074). Revision 1 of the generator adds real-distribution pauses at every clause break on top of those, so D carries about 0.75 s of interior silence per clip, 0.129 of its length. Real train-pool clips are also longer (median 14.8 s against 5.8 s), so a per-clause pause count is not a per-second pause density. Earnings-21 passed after revision 1 because its real clips contain more silence (median 0.122), which left room for the added pauses.
  **Revision 2 (the whole change; the 0.147 limit, the frame rule, the pause-length distribution, the edge-silence draws, the noise-filled pauses, the text, the voices and the TTS cache are unchanged).** For each D clip, draw a target interior-silence fraction f from the per-clip interior-silence fractions of the real clips used for the statistics (all 201 train-pool short clips for arm D; only the N real clips for arm F, per the fairness rule). Measure the interior silence s_int of the concatenated trimmed pieces with the same frame rule. Insert s_ins = max(0, (f*L - s_int)/(1 - f)) seconds in total, where L is the speech length, split over the clause breaks by drawing one pause length per break from the real interior-pause distribution and rescaling the draws to sum to s_ins. A one-piece clip receives no inserted pause. This is derived from the diagnosis, not searched over: no parameter is tried at more than one value. It is selected by the environment variable S2R_D_REVISION=2, set for Earnings-22 only; the Earnings-21 corpus and every Earnings-21 result stay on revision 1.
  **Stop rule.** The check is run once on the revision 2 corpus (attempt 2). If |Cliff's delta| is not below 0.147, the result is reported to the owner and the generator is not changed further without sign-off. If it passes, D, C2 and F are built and Earnings-22 training starts only after the owner has read the provenance report (owner decision 4).
- 2026-12-11, Earnings-22 arm D matching check, attempt 2 (generator revision 2, built at commit `86b450c` from a clean checkout, `results/earnings22/corpus_report_attempt2.json`): FAILED. |Cliff's delta| of silence fraction was 0.309 against the 0.147 limit (D median silence fraction 0.115 against 0.074 for real; attempt 1 was 0.359). 528 of 529 candidates passed both quality checks, as in attempt 1. Per the stop rule above, the generator is not changed further, no F corpus was built, no model was trained and no Earnings-22 clip was decoded. Measurements only, no revision made (`results/earnings22/d_diagnosis_attempt2.json`): D interior silence is 0.66 s per clip against 1.10 s for real, but D clips are 5.7 s long against 14.8 s, so the fraction is still 0.116 against 0.074. For clips where the TTS speech's own interior pauses already exceed the drawn target, revision 2 inserts nothing and cannot remove them. Whether a generator that also shortens those intrinsic pauses would pass has not been tried. The decision on how to proceed is the owner's.
- 2026-12-11, Earnings-22: D gate decision and B-only replication (owner decision on the D matching check, written before any Earnings-22 training or decoding).
  1. *Status of the D-dependent tests.* The Earnings-22 D matching check failed twice under the stop rule (attempt 1: 0.359, attempt 2: 0.309, limit 0.147; both attempts and both diagnoses are above in this log and in `results/earnings22/`). No third generator is built and the gate is unchanged. The Earnings-22 tests H2rep (D minus C2) and H4m (F_m(N) minus B(N)) are therefore **not run**, and the arms C2, D, E, F and F_m are not trained on Earnings-22. This supersedes the 40-adapter design of the 2026-12-11 split lock, and the Holm family of four in that entry no longer exists.
  2. *Finding recorded.* On Earnings-22 the interior pauses that Edge-TTS speech already contains take about 0.075 of a clip (0.49 s per C2 clip, median clip 6.5 s), which equals the whole silence fraction of real train-pool speech (0.074). Inserting pauses on top can therefore not match real speech; revision 1 overshoots (0.135) and revision 2, which counted the intrinsic pauses against a per-clip budget, still ends at 0.115 because it cannot remove pauses the TTS already has. Earnings-21 passed after revision 1 because its real clips contain more silence (median 0.122). This is a statement about these two corpora and this generator, not a general claim about pause-matched synthesis.
  3. *What is replicated instead (parts that do not depend on D).* Arm B and frozen arm A on the Earnings-22 test partition (418 clips, 20 calls, fingerprint ec8b849f...a7779), with the locked sil decoder.
     - **Training, 20 adapters.** B(N) for N = 10, 25, 50 and 100 clips (the same budgets as Earnings-21) at seeds 11, 22, 33, 44 and 55, so 4 budgets x 5 seeds = 20 adapters. (The owner message said 15 adapters, which is the count for N = 10, 25 and 50 only; E22-H1 needs B(100), so N = 100 is included and the count is 20. Reported to the owner with this amendment.) Each adapter: 100 optimizer steps, effective batch 8 (2 x 4 accumulation), learning rate 5e-5, warmup 5 steps, fp16, LoRA r = 32, alpha 64, dropout 0.05, targets q_proj, k_proj, v_proj, out_proj, fc1, fc2 (`configs/financial_finetune.yaml`), `scripts/train_real.py`. Clips: the first N of a permutation, seeded by the run seed, of the 201 short train-pool clips (`train_pool_short_manifest.parquet`), so budgets are nested within a seed. Output directories `checkpoints/synth2real_e22/armB/n<N>_seed<s>`.
     - **Provenance.** Base model `openai/whisper-small` at the pinned revision `973afd24965f72e36ca33b3055d56a652f456b4d` (checked against the revision actually loaded; a mismatch stops the run). Every run and decode runs from a clean checkout of this repository on branch `synth2real-v2` (`C:\s2r\repo_v2`; the orchestrator refuses to start if tracked files differ from the commit) and records the git commit, `git_dirty` and the base-model revision in its record. The Earnings-21 runs did not log the revision (see RESULTS.md, 2026-12-11 provenance note).
     - **Decoding.** Frozen A (once) and the 20 B adapters on the Earnings-22 test manifest, sil decoder exactly as locked (`scripts/run_earnings22.py decode`, which uses `scripts/decode_dev_candidates.py`), 21 decodes. Test audio is not touched before training finishes.
  4. *Pre-specified analysis (`scripts/analyze_earnings22.py`, committed before training, self-test passing).*
     - **E22-H1: B(100) minus B(10), overall WER.** A single test, so no family correction (the Holm-adjusted interval with k = 1 is the 95% interval). Supported if the call-clustered paired 95% interval (calls resampled, 10,000 resamples, bootstrap seed 20261209) has an upper bound below zero **and** the seed-mean WER falls at every step 10 to 25 to 50 to 100. The call-only interval is the rule. The two-level interval (calls, then each arm's five seeds) is reported next to it and does not replace it.
     - **Descriptive, no decision rule:** each B(N) minus frozen A with call-only and two-level 95% intervals (B(100) minus A is the flatness check used on Earnings-21); domain-turn WER with a low-n flag; system WER and seed ranges.
     - **Sensitivity:** E22-H1 and the B-versus-A contrasts without call 4461799 (19 calls), preregistered in the 2026-12-11 corrections.
     - **Duplication, labelled as such:** the number of clips per system whose hypothesis has more than 1.6 times the reference words (sum over seeds), reported. A **post hoc** sensitivity analysis, not preregistered and labelled so wherever it appears, drops every clip flagged in any system or seed from all arms equally and recomputes E22-H1 and the B-versus-A contrasts.
     - The analysis is reported whichever way it comes out.
- 2026-12-12, EXPLORATORY step on decoding loops (owner decision 2 on the Earnings-22 B report). Exploratory, not preregistered, no new training, bounded: it stops after parts (a) and (b), whatever they show. The confirmatory results (E22-H1 not supported; B10 to B50 beat A; B100's interval includes zero; Earnings-21 v2 numbers) are written to RESULTS.md as reported and nothing here changes them.
  (a) *Describe the looping from existing decodes (no decoding).* Existing sil decodes on both test sets (`results/v2_redecode_sil/`, `results/earnings22/redecode_sil/`). Flag = hypothesis words above 1.6 times reference words after the section 7 normaliser, as locked. (i) Flagged-clip rate (flagged decodes / all decodes) by arm and N, per corpus. (ii) The same by clip duration, bins fixed now: under 5 s, 5 to 30 s, over 30 s (`duration_seconds` of the manifest). (iii) The same for short references, defined now as at most 15 reference words, split into disfluent (the raw reference contains a word ending in a hyphen, or any of uh, um, hmm, mm, inaudible, case-insensitive) and fluent, against longer references. (iv) The duration distribution (n, mean, median, 10/25/75/90th percentiles, maximum) of the train-pool short clips against the test clips, per corpus.
  (b) *One decode-time guard, chosen now and not tuned.* Whisper's standard compression-ratio fallback, applied per decoded segment (the unit of the locked sil decoder; a clip of 30 s or less is one segment): the segment text is decoded greedily as in the locked decoder; if its gzip compression ratio (UTF-8 bytes divided by zlib-compressed bytes, as in the reference Whisper implementation) is above 2.4, the segment is re-decoded by sampling at temperature 0.2, then 0.4, 0.6, 0.8, 1.0, taking the first result with ratio at most 2.4; if none passes, the last attempt (temperature 1.0) is kept, as in the reference implementation. `torch.manual_seed(20261212)` is set before every sampled attempt and fallback segments are decoded one at a time, so the result does not depend on batching. No log-probability or no-speech threshold is used. Nothing else about the locked sil decoder changes (segmentation, base-model revision, language, task). The decoder is named `silfb`; the numbers of triggered and exhausted segments are recorded in every output file.
  *Scope reading, flagged to the owner:* "every arm" is taken to mean the arms that enter the recomputed quantities, that is frozen A and B(10, 25, 50, 100) at five seeds, on both test sets (Earnings-21: 254 clips; Earnings-22: 418 clips), 21 decodes each. The other Earnings-21 arms (C, C2, D, E, E0, F, F_m) are not re-decoded with the guard because no recomputed quantity uses them.
  *Analysis:* E22-H1 (B(100) minus B(10)) and each B arm against A, call-only and two-level 95%, recomputed on both corpora with `scripts/analyze_earnings22.py` (it gains a `--manifest` option for the Earnings-21 test set; its self-test against the Earnings-21 outputs is re-run), plus the flag counts and the post hoc drop-flagged variant with the same labels as before. Reported in a separate block next to the confirmatory numbers, labelled EXPLORATORY.
  *Runs from a clean checkout* (`C:\s2r\repo_v2`) with the pinned base-model revision; commit and revision are recorded in every decode file.

## 14. Threats to validity

- Eleven test calls is a small number of clusters, so intervals will be wide and small effects will not be detectable. Section 7 reports intervals rather than only p-values for that reason.
- 18 of 44 calls are excluded for misalignment, which may bias the calls in use (for example towards simpler turn-taking). Not verifiable.
- Turn boundaries come from diarisation, not from forced alignment of words, so a few reference words may sit just outside a boundary. This affects every arm equally.
- Speaker overlap between partitions cannot be ruled out.
- The synthetic voices are one vendor's neural voices. Results do not transfer to other synthesis systems.
- The earlier regression evidence rests on 20 clips, one of which carries the common-speech effect.
- Decoding is greedy with chunked long-form inference; other decoding settings may change absolute WER.

## 15. Sign-off

- Project owner approval and lock date: delegated approval, 2026-12-08 (owner message: "go ahead ... proceed with your best decisions and today can be the lock date")
- Phase 0 gate result is recorded in RESULTS.md.
