# synth2real results

Per-phase blocks below are written by scripts from committed artifacts and cite them; the summary
section is prose written after the numbers existed and quotes them from those blocks.

Plan: locked 2026-12-08 (`PLAN.md`), with dated amendments in its section 13. All phases have run.

**v2 (2026-12-10 to 2026-12-12):** the final v2 summary, with every part labelled confirmatory, post hoc or exploratory, is the last section of this file ("v2 final summary"). The v1 summary below is the v1 record and is unchanged.

## Summary

**Question.** With a little real in-domain speech, can synthetic speech matched to real recordings make a Whisper-small LoRA adapter beat one trained on the real clips alone, on unseen calls?

**Answer from the sealed test partition (11 calls, 254 turns): no evidence that it can.**

- **H1, real-only data efficiency: supported.** Test WER falls from 11.47% (10 clips) to 10.76%, 10.07% and 9.76% (100 clips), against 15.65% for the frozen model. B(100) minus B(10) is -1.70 pp, Holm-adjusted interval [-2.34, -1.03].
- **H4, real plus matched synthetic beats real-only at 50 clips or fewer: not supported at any budget.** F(10), F(25) and F(50) minus B(N) are -0.10, -0.06 and +0.19 pp, each with an adjusted interval that includes zero. The common-speech non-inferiority condition holds at every budget, so adding synthetic speech did no measurable harm and no measurable good. This is the main question and the answer is a null. A post-hoc sensitivity analysis that matched F's real-clip exposure to B's (see the Phase 4 section) did not rescue it: F_m minus B was +0.30, +1.90 and +2.82 pp at 10, 25 and 50 clips, so more synthetic exposure made things worse, not better. It is exploratory and does not change the headline.
- **H3, classifier selection beats keeping all synthetic clips: not supported.** E minus E0 is +0.12 pp [-0.19, +0.74]. The classifier separates real from synthetic almost perfectly (out-of-fold AUROC 0.9998), so it ranked clips that all look clearly synthetic.
- **H2, pause matching removes the naive-synthetic regression: supported by the preregistered rule, but the effect is mostly a decoding artifact on one clip.** D minus C2 is -0.92 pp, adjusted interval [-3.19, -0.04]. On dev the same contrast was +0.19 pp. A post-hoc check (exploratory section below) found that one 136 s test turn is decoded as duplicated text in four of C2's five seeds, which alone adds 0.75 pp to C2's mean WER. Without that turn, D minus C2 is -0.17 pp (95% interval [-0.32, -0.06]), a small effect in the hypothesised direction. The mechanism is not isolated: D also differs from C2 in being assembled from separately synthesised clause pieces.
- **Out-of-domain (24 medical-dictation clips):** no arm differs from frozen Whisper-small with an interval that excludes zero (B(100) +1.58, F(50) +2.11, D -1.44 pp; frozen 24.93%). Seed-to-seed spread is large (B(100) per-seed WER ranges from 22.08% to 34.23%).

**What the diagnosis found along the way (Phases 0 to 3).**
- The earlier naive-synthetic regression reproduces on 15 calls but is small (+0.78 pp overall) and is not specific to silence: it appears in every silence, speaking-rate and SNR band. On the test partition arm C is +0.38 pp [+0.06, +0.69] against frozen.
- The earlier "stable common-speech regression" came from one clip, and the earlier "interval excludes zero" held only when resampling seeds, not calls.
- Naive synthetic speech has more silence than real speech (median silence fraction 0.236 against 0.122), the opposite of the premise that real speech has more pauses.

**Limits.**
- 11 test calls and 4 dev calls are few clusters. Small effects are not detectable, so the nulls above mean "no effect found at this size", not "no effect".
- F gives real clips half the exposure B gets at the same step count (PLAN.md section 13, 2026-12-09). That design favours B and may understate any benefit of F.
- The step count (100) was chosen from one seed on dev and the dev grid was not monotone.
- Only 26 of 44 calls align and are used; domain-term turns are rare (21 in test), so domain WER is descriptive only.
- One TTS vendor and one base model (Whisper-small). Nothing here transfers to other synthesis systems or larger models without testing.
- C2 and the extra arm E0 were added by the plan author, with the owner delegating the decision.

## Reproduction

Figures regenerate from the report JSONs with `scripts/make_phase{1,2,3,4}_results.py` and `scripts/analyze_phase4.py`. Training and decoding launchers are `scripts/run_phase{1,2,3,4}.py`, `scripts/run_ood.py`. Adapters stay on the training machine and are not committed.

## Test-exposure log

Phases 0 to 3 did not open the test partition; calls evaluated in them are listed in each phase block.

**2026-12-09: the test partition is opened for Phase 4** (11 calls), after the Phase 3 report, as PLAN.md section 13 specifies. From this point test turn texts and audio exist in this repository's working data. Test is decoded once per system (five seeds each) and no choice is made from test results.

## Phase 0: harness and reproduction of the known regression

<!-- BEGIN PHASE0 -->
Report: `synth2real/results/phase0/armC_vs_armA.json` (schema 1).
Manifest: `synth2real\data\earnings21\phase0_manifest.parquet`, 339 turns, fingerprint `1e60bbb7d45ac0e6afc6dfae2eb2039d4ddb4b00ddfa9c5851c58cb1d728c3bb`.
Config sha256 `29550778ff8979c6446bac71e6a71996c932582549316862f5c2bcb701edb483`; vocabulary sha256 `27678f147dbbf03e76e27cdc8a94afb03436b6f51320d92c7747dd0a5b0cc3ba`.
Arm C: 5 adapters, per-seed overall WER % 15.85, 15.34, 15.47, 15.69, 15.16.
Arm A: frozen `openai/whisper-small`, overall WER % 14.72.
Adapter fingerprints: `064f4faccc9b`, `5b4bb9cc211e`, `d0e1748cd988`, `1190c5f90d5a`, `621ba6e28cca`.

```
C (naive synthetic) versus A (frozen); intervals are 95%, calls resampled

slice                              clips calls  words  model WER %             reference WER %         model - reference, pp      flag
--------------------------------------------------------------------------------------------------------------------------------------
overall                              339    15  47389   15.50 [13.60, 17.72]    14.72 [12.99, 16.58]    +0.78 [+0.27, +1.44]     

domain_terms                          27     8   7357   12.53 [10.21, 15.32]    11.38 [8.29, 14.73]     +1.15 [+0.20, +2.32]     

common_speech                        312    15  40032   16.05 [13.98, 18.35]    15.34 [13.59, 17.17]    +0.71 [+0.11, +1.50]     

silence_fraction [-inf, 0.08408)     113    14  18060   15.55 [11.62, 19.53]    14.41 [11.59, 16.99]    +1.13 [-0.05, +2.58]     
silence_fraction [0.08408, 0.1685)   113    14  15682   13.93 [11.95, 16.43]    13.31 [11.08, 15.99]    +0.62 [+0.12, +1.20]     
silence_fraction [0.1685, +inf)      113    14  13647   17.24 [14.96, 20.09]    16.74 [14.43, 19.43]    +0.49 [-0.16, +1.09]     

speaking_rate [-inf, 2.71)           113    15  13418   14.79 [12.25, 18.29]    14.20 [11.41, 17.60]    +0.60 [+0.17, +1.22]     
speaking_rate [2.71, 3.192)          113    15  20858   15.82 [12.60, 19.72]    14.83 [12.01, 17.59]    +0.99 [-0.07, +2.44]     
speaking_rate [3.192, +inf)          113    15  13113   15.71 [14.39, 17.08]    15.08 [13.77, 16.70]    +0.63 [-0.04, +1.19]     

snr_band [-inf, 27.92)               113    14  15054   16.19 [12.50, 20.77]    15.35 [12.61, 18.65]    +0.84 [-0.55, +2.73]     
snr_band [27.92, 32.08)              113    14  20501   15.31 [13.55, 16.83]    14.41 [12.60, 15.96]    +0.89 [+0.46, +1.38]     
snr_band [32.08, +inf)               113    14  11834   14.95 [13.23, 17.57]    14.45 [12.73, 17.00]    +0.50 [+0.18, +0.87]     
```

Bin edges (computed on this manifest, as the Phase 0 config states):

- silence_fraction (silence_fraction): 0, 0.08408, 0.1685, 0.7109
- speaking_rate (speaking_rate_wps): 0.5371, 2.71, 3.192, 7.381
- snr_band (heuristic_snr_db): 1.786, 27.92, 32.08, 42.49

Gate (PLAN.md section 10):

- **G0a** (C minus A, overall, interval above zero): +0.78 pp [+0.27, +1.44] -> **met**.
- **G0b** (silence-fraction slice, interval above zero in at least one band): silence_fraction [-inf, 0.08408): not above zero; silence_fraction [0.08408, 0.1685): above zero; silence_fraction [0.1685, +inf): not above zero -> **met**.
- **Phase 0 gate: PASS.**

Test partition: not used. Calls evaluated: train pool and dev (15 calls).

Mechanical reading of the slices (counts, not interpretation):

- silence_fraction: C minus A has a positive point estimate in 3 of 3 bands.
- speaking_rate: C minus A has a positive point estimate in 3 of 3 bands.
- snr_band: C minus A has a positive point estimate in 3 of 3 bands.
- silence-fraction point estimates by band, low to high: +1.13, +0.62, +0.49 pp.
- Common-speech C minus A interval half-width on this set: 0.70 pp (15 calls).
- Arm C training corpus (`synth2real/results/phase0/armC_corpus_report.json`): 294 training clips (this is K in PLAN.md section 3), 490 generated in total.
- Training provenance per seed: `synth2real/results/phase0/armC_provenance/`; per-clip predictions: `synth2real/results/phase0/predictions/`.
<!-- END PHASE0 -->

**Gate handling (added 2026-12-10, no result or threshold changed).** G0a and G0b were both met by their written rules, G0b through the middle silence band only. The silence slice did not single out silence: the effect is positive in every silence, rate and SNR band. The brief wanted the silence slice to show the regression specifically, and the written G0b was weaker than that. The handback reported this, and work continued on the owner's go-ahead. Details: `PLAN.md` section 13, entry of 2026-12-10.

## Phase 1: real-only data efficiency (arm B)

<!-- BEGIN PHASE1 -->

Scored on the **dev partition** (4 calls, 83 turns; PLAN.md section 13), five seeds per budget, 100 optimizer steps at effective batch 8. Intervals resample calls (4 clusters), so they are wide. Test was not decoded.

**Step-count calibration** (B, N=50, seed 11, dev overall WER; `results/phase1/calibration.json`): 50 steps 16.30%, 100 steps 12.95%, 200 steps 14.00%, 400 steps 14.67%. Chosen: 100. The grid is not monotone; the choice rests on one seed.

| Arm | Dev overall WER (mean of 5 seeds) | Minus A (pp) [95% CI] | Report |
|---|---:|---|---|
| A frozen | 15.50% | | `curve_B10_vs_A.json` |
| B(10) | 13.83% | -1.67 [-3.12, +0.45] | `curve_B10_vs_A.json` |
| B(25) | 13.55% | -1.96 [-3.87, +0.85] | `curve_B25_vs_A.json` |
| B(50) | 13.52% | -1.99 [-3.72, +0.05] | `curve_B50_vs_A.json` |
| B(100) | 12.30% | -3.21 [-4.88, -0.75] | `curve_B100_vs_A.json` |

B(100) minus B(10): -1.53 pp [-1.98, -0.87] (`curve_B100_vs_B10.json`). Holm adjustment is applied only in Phase 4 on test; these dev numbers are unadjusted.

Stop-rule reading (PLAN.md section 7: flat if the interval for B(100) minus A includes zero): see the B(100) row. Per-run reports: `results/phase1/B_n*_seed*.json`; adapters and run provenance stay on the training machine (`checkpoints/`, gitignored).

<!-- END PHASE1 -->

## Phase 2: pause matching (arms C2, D)

<!-- BEGIN PHASE2 -->

Scored on the **dev partition** (4 calls, 83 turns), five seeds per arm, repository LoRA config unchanged. C2 and D take their text from train-pool turns, so train-pool calls are not used for scoring (PLAN.md section 13). Intervals resample calls and are narrow here only because the seed-averaged predictions of the arms are very close to each other; with 4 calls they should not be read as precise.

**Matching check** (`results/phase2/corpus_report.json`; attempt 1 in `corpus_report_attempt1.json`): |Cliff's delta| of silence fraction versus real train-pool clips, limit 0.147.

| Corpus | Median silence fraction | Cliff's delta vs real | Result |
|---|---:|---:|---|
| Real train-pool clips | 0.122 | | |
| C2 (naive) | 0.236 | +0.662 | |
| D attempt 1 | 0.145 | +0.160 | failed, generator revised |
| D attempt 2 (trained) | 0.134 | +0.075 | passed |

Naive synthesis has *more* silence than the real clips (median 0.236 against 0.122), because its clips are short single sentences with edge silence. The mismatch runs opposite to the 'real speech has more pauses' picture.

| Contrast (dev overall WER) | Model | Reference | Difference, pp [95% CI] | Report |
|---|---:|---:|---|---|
| C2 minus A | 15.44% | 15.50% | -0.06 [-0.44, +0.17] | `C2_vs_A.json` |
| D minus A | 15.63% | 15.50% | +0.12 [-0.26, +0.42] | `D_vs_A.json` |
| D minus C2 (H2) | 15.63% | 15.44% | +0.19 [+0.09, +0.26] | `D_vs_C2.json` |
| D minus C | 15.63% | 15.96% | -0.33 [-0.92, +0.12] | `D_vs_C.json` |
| C2 minus C (exploratory, not preregistered) | 15.44% | 15.96% | -0.52 [-1.07, -0.11] | `C2_vs_C_exploratory.json` |

**H2 reading (PLAN.md section 7: supported if the adjusted interval for D minus C2 excludes zero on the negative side).** D minus C2 is positive: D is slightly worse than C2 on dev, so H2 is not supported on dev. Holm adjustment and the test partition come in Phase 4.

**Stop rule reading (PLAN.md section 10).** D minus C2 does not exclude zero on the negative side. The slices (`results/phase2/D_vs_C2.json`, silence-fraction bands) show no band where D beats C2. The exploratory contrast C2 minus C is negative: C2 uses the same voices as C but real-sentence text instead of templates, and shows no regression against A (C2 minus A within 0.1 pp of zero), while C is worse than A on dev. That points at text and content rather than pauses as the driver, but it is one exploratory contrast on 4 calls and is not evidence on its own. Whether to continue is the owner's decision at this gate.

Caveat on D versus C2: D also differs in being built from separately synthesised clause pieces, not only in its pauses (PLAN.md section 4).

<!-- END PHASE2 -->

## Phase 3: learned selection (arms E0, E)

<!-- BEGIN PHASE3 -->

Scored on the **dev partition** (4 calls, 83 turns), five seeds per arm, repository LoRA config unchanged (E and E0 have 147 training clips, so 5 epochs is about half the optimizer steps of D). Both arms reuse D's validation set. Test was not decoded.

**Classifier** (`results/phase3/selection_report.json`, `data/synthetic/selection_scores.csv`): logistic regression on 8 acoustic descriptors, real train-pool clips versus D train clips, out-of-fold AUROC **0.9998** (real grouped by call, synthetic by voice). The two classes are almost perfectly separable, so even after pause matching D is far from real on these descriptors.

| Set | Clips | Median P(real) | Median silence fraction | Median duration (s) |
|---|---:|---:|---:|---:|
| D | 294 | 0.0066 | 0.134 | 5.98 |
| E | 147 | 0.0200 | 0.137 | 5.57 |
| E0 | 147 | 0.0060 | 0.133 | 6.16 |

E and E0 share 70 of 147 clips. E keeps the least synthetic-looking clips, but all of them still score as clearly synthetic.

| Contrast (dev overall WER) | Model | Reference | Difference, pp [95% CI] | Report |
|---|---:|---:|---|---|
| E minus A | 15.93% | 15.50% | +0.43 [-0.16, +1.27] | `E_vs_A.json` |
| E0 minus A | 15.59% | 15.50% | +0.09 [-0.23, +0.34] | `E0_vs_A.json` |
| E minus E0 (H3) | 15.93% | 15.59% | +0.34 [-0.04, +1.11] | `E_vs_E0.json` |
| E minus D (arm F choice) | 15.93% | 15.63% | +0.30 [-0.40, +1.48] | `E_vs_D.json` |
| E0 minus D | 15.59% | 15.63% | -0.03 [-0.43, +0.37] | `E0_vs_D.json` |

**H3 reading (supported if the adjusted interval for E minus E0 excludes zero on the negative side).** E minus E0 is +0.34 pp with an interval that includes zero and points the wrong way, so H3 is not supported on dev. Selection by this classifier did not beat a random half of the same corpus.

**Arm F choice (PLAN.md section 8: E only if E beats D with an interval excluding zero).** E minus D is +0.30 pp [-0.40, +1.48], which does not exclude zero in the favourable direction. **Arm F will use D.**

Across Phases 0 to 3 on dev, no synthetic-only arm (C2, D, E, E0) is better than the frozen model by an interval that excludes zero; see the per-phase tables. Phase 4 (arm F, the sealed test evaluation, Holm correction, out-of-domain check) is the remaining work and has not started.

<!-- END PHASE3 -->

## Phase 4: mixture, sealed test, out-of-domain check (arm F)

<!-- BEGIN PHASE4 -->

Sealed test partition: 11 calls, 254 turns (21 domain-term turns), 3.6 h, decoded once per system, five seeds per system. Intervals resample the 11 calls (10,000 resamples). Holm step-down over the six primary tests, adjusted interval at level 1 - 0.05/k (PLAN.md section 7). Source: `results/phase4/analysis.json`, regenerated by `scripts/analyze_phase4.py` from the per-contrast reports in `results/phase4/`.

**Primary tests (negative difference means the first system is better):**

| Test | Contrast | Estimate, pp | Bootstrap p | Holm k | Adjusted 95%-level interval, pp | Supported? |
|---|---|---:|---:|---:|---|---|
| H1 | B(100) minus B(10) | -1.70 | 0.0000 | 6 | [-2.34, -1.03] | yes |
| H2 | D minus C2 | -0.92 | 0.0006 | 5 | [-3.19, -0.04] | yes |
| H4_N50 | F(50) minus B(50) | +0.19 | 0.1686 | 4 | [-0.11, +0.58] | no |
| H3 | E minus E0 | +0.12 | 0.6524 | 3 | [-0.19, +0.74] | no |
| H4_N25 | F(25) minus B(25) | -0.06 | 0.6608 | 2 | [-0.37, +0.36] | no |
| H4_N10 | F(10) minus B(10) | -0.10 | 0.6908 | 1 | [-0.56, +0.39] | no |

**H4 common-speech non-inferiority** (upper bound of the 95% paired interval for common-speech WER of F(N) minus B(N), limit M = 1.0 pp):

| N | F minus B, common speech, pp [95% CI] | Non-inferior? |
|---:|---|---|
| 10 | -0.07 [-0.55, +0.43] | yes |
| 25 | -0.21 [-0.40, -0.03] | yes |
| 50 | +0.17 [-0.11, +0.51] | yes |

**Every system against frozen Whisper-small, test overall WER** (frozen: 15.65%; per-seed WERs are in each report's `systems.model.per_trial_overall_wer`):

| System | WER, mean of 5 seeds | Minus A, pp [95% CI] | Report |
|---|---:|---|---|
| B10 | 11.47% | -4.18 [-5.39, -2.99] | `B10_vs_A.json` |
| B25 | 10.76% | -4.89 [-6.38, -3.37] | `B25_vs_A.json` |
| B50 | 10.07% | -5.58 [-7.04, -4.19] | `B50_vs_A.json` |
| B100 | 9.76% | -5.88 [-7.47, -4.35] | `B100_vs_A.json` |
| C | 16.03% | +0.38 [+0.06, +0.69] | `C_vs_A.json` |
| C2 | 15.94% | +0.30 [-0.76, +2.09] | `C2_vs_A.json` |
| D | 15.02% | -0.63 [-1.06, -0.28] | `D_vs_A.json` |
| E | 15.41% | -0.24 [-0.68, +0.38] | `E_vs_A.json` |
| E0 | 15.29% | -0.36 [-0.63, -0.12] | `E0_vs_A.json` |
| F10 | 11.37% | -4.28 [-5.84, -2.76] | `F10_vs_A.json` |
| F25 | 10.70% | -4.94 [-6.61, -3.26] | `F25_vs_A.json` |
| F50 | 10.26% | -5.39 [-6.89, -3.92] | `F50_vs_A.json` |

H1 is supported: the Holm-adjusted interval excludes zero and the point estimates fall at every step (10 to 25 to 50 to 100). The curve is not flat (B(100) minus A excludes zero). H4 is not supported at every budget tested.

**Out-of-domain check** (24 English medical-dictation clips, corti/med-dictate, evaluation only; each clip is its own cluster, so intervals are over clips; `results/ood/`):

| System | WER | Frozen WER | Difference, pp [95% CI] |
|---|---:|---:|---|
| B100 | 26.51% | 24.93% | +1.58 [-5.11, +8.63] |
| F50 | 27.04% | 24.93% | +2.11 [-3.93, +8.89] |
| D | 23.49% | 24.93% | -1.44 [-6.33, +3.84] |

<!-- END PHASE4 -->

<!-- BEGIN SENSITIVITY -->

### H4 sensitivity analysis: F with real exposure matched to B (not confirmatory)

Specified in `PLAN.md` section 13 (entry of 2026-12-10) before any run, after the test partition had been opened and analysed. It does not enter the Holm family of the primary tests, it does not change the primary table or the headline, and a result in either direction would not turn H4 into a supported hypothesis. Arm F_m(N): the same N real clips and the same synthetic corpus as F(N), 200 optimizer steps at effective batch 8, 50% real and 50% synthetic examples, so real exposure (800 examples) equals B(N) at 100 steps. Known confounds: total steps and synthetic exposure both double relative to F; the dev calibration found B at 200 steps worse than at 100 for N=50. Source: `results/sensitivity/analysis.json` (`scripts/analyze_sensitivity.py`).

| N | F_m minus B, overall, pp | Unadjusted 95% interval | Holm k (3-test family) | Holm-adjusted interval | Common speech, F_m minus B, pp [95% CI] | Non-inferior (M = 1.0)? | F_m minus F, pp [95% CI] |
|---:|---:|---|---:|---|---|---|---|
| 10 | +0.30 | [-0.45, +1.26] | 1 | [-0.45, +1.26] | +0.13 [-0.59, +1.10] | no | +0.40 [-0.41, +1.21] |
| 25 | +1.90 | [+0.52, +3.97] | 2 | [+0.42, +4.43] | +1.76 [+0.22, +4.08] | no | +1.96 [+0.59, +4.04] |
| 50 | +2.82 | [+0.70, +5.35] | 3 | [+0.51, +5.91] | +2.11 [+0.44, +4.43] | no | +2.63 [+0.63, +4.99] |

<!-- END SENSITIVITY -->

## Exploratory: training health and seed instability (2026-12-11; not preregistered)

Question: do the seeds whose test WER lands near frozen (15.65%) reflect training that failed? Method: existing training logs and adapters only (no new training, no new decoding). Per-run table: [`results/training_health/table.md`](results/training_health/table.md), from `scripts/collect_training_stats.py` (run on the training machine), `scripts/collect_error_profile.py`, `scripts/collect_clip_flip.py` and `scripts/report_training_health.py`. "Near frozen" was fixed as within 1.0 pp of frozen before the table was read. Arm C has no training log (it ran in Phase 0, before logs were kept), so only its adapter size is available.

**Training was sound in every run with a log (74 of 79 adapters).**
- Loss fell in every run; the learning rate decays linearly to about 1e-6 or below; no adapter module contains NaN; every adapter has a non-zero update.
- Five runs (B(100) seed 44, F(10) seeds 22 and 55, F_m(10) seed 44, F_m(25) seed 55) each have one logged non-finite `grad_norm`. Loss kept falling afterwards. This is consistent with a skipped fp16 loss-scale step but I did not verify the cause.
- Real-trained arms moved the adapter further (update norm 2.5 to 3.0 for B and F, 3.9 to 4.1 for F_m) than synthetic-only arms (1.0 to 2.2). So the synthetic-only arms land near frozen because they change the model little, not because training failed. E and E0 have only about 23 optimizer steps (147 clips, 5 epochs) and end at loss about 1.38 against 0.47 for D, so they are under-trained by the plan's design.
- The three F_m seeds near frozen (N=25 seed 11; N=50 seeds 11 and 33) trained normally and to very low loss (0.04 to 0.07, against 0.12 to 0.37 for B). They are over-fitted, not failed.

**The seed-to-seed jumps are produced by long-turn duplication in chunked decoding.** In the flagged outputs the hypothesis is far longer than the reference (for example 734 words for a 367-word reference, 990 for 669), i.e. a long turn is emitted roughly twice. Counting clips with more than 1.5 times the reference length (reference at least 50 words), over the 75 adapters with cached test predictions: C2 has 4 instances, F_m has 26 (3, 11 and 12 at N = 10, 25 and 50), F has 3, B has 2, and D, E, E0, C have none at that threshold (the E and E0 jumps sit at 1.48 times, just under it). A few turns account for most instances (the 136 s turn `d00a1e77740f2114` appears in 9 adapters). F_m's insertions per adapter run from about 700 to about 2,500 against 380 for typical well-behaved outputs. This is a property of the evaluation pipeline (30 s chunks, 5 s stride) interacting with some adapters, and it adds noise of up to about 1 pp per flipped turn to every arm. It was not anticipated in the plan.

**Consequences.**
- H2: see the summary. One turn explains 0.75 of the 0.92 pp.
- Sensitivity analysis (F_m worse than B): F_m has far more duplicated turns than B, so part of its deficit is this artifact amplified by over-fitting. The exploratory result still does not support F_m beating B.
- H4 and H1 were computed with the same pipeline and are less affected (B and F have 2 and 3 flagged instances in 40 adapters), but the intervals include this noise.
- No preregistered result has been changed. A decoding fix would require a new, preregistered decode of every arm.


Reading, stated plainly: matching real exposure did not help. F_m is worse than B at every budget, and the gap grows with N (the 25 and 50 intervals exclude zero on the positive side, i.e. F_m is worse; the Holm-adjusted intervals also exclude zero in that direction, so no Holm-significant benefit exists). Common-speech non-inferiority fails at all three budgets (at N=10 the point estimate is +0.13 pp but the upper bound exceeds 1.0 pp). The per-seed WERs are spread widely (for example F_m at N=50 ranges from 9.95% to 15.23% against B at 9.76% to 10.43%), and several F_m seeds sit near the frozen model's 15.65%. The cause has not been investigated; the amendment listed doubled total steps and doubled synthetic exposure as confounds, and this result cannot separate them. This is a sensitivity analysis on an open test partition, not a confirmatory result.


## v2 (2026-12-10 onward; v1 results above are unchanged)

Preregistration: PLAN.md section 13, entries "v2 preregistration" and "decoder lock".

### Step 6, company grouping (Earnings-21)
44 calls, 44 distinct companies (`_source_cache/file-metadata.csv`), each call in one partition. No company is on both sides of any split. Speaker identity across companies is not recorded, so shared speakers cannot be ruled out (Not verifiable).

### Step 4, decoder comparison on dev
Generated by `scripts/decode_dev_candidates.py` and `scripts/select_decoder.py`; files in `results/v2_decoder_dev/` (`selection.md`).

Dev clips: 83. 16 systems per decoder (A, B100 x5, C2 x5, D x5). Flag: hypothesis words > 1.6 x reference words.

| decoder | decodes | mean dev WER % | frozen A WER % | flagged clips (sum) | empty outputs | dropped by rule (i) |
|---|---:|---:|---:|---:|---:|---|
| seq | 16 | 15.23 | 15.92 | 15 | 0 | False |
| sil | 16 | 15.56 | 16.37 | 15 | 0 | False |
| v1 | 16 | 14.56 | 15.55 | 11 | 0 | False |

Mean dev WER by system and decoder (%):

| system   |   seq |   sil |    v1 |
|:---------|------:|------:|------:|
| A        | 15.92 | 16.37 | 15.55 |
| B100     | 13.31 | 13.22 | 12.34 |
| C2       | 16.08 | 16.74 | 15.52 |
| D        | 16.17 | 16.55 | 15.63 |

**Chosen by the rule: v1**

Decoder locked by the preregistered rule: v1. Neither alternative reduced flagged clips. The flagged dev clips are two short clips that every decoder handles identically, so dev has no long-turn duplication and could not separate the decoders on that problem. No Earnings-21 test re-decode was run, because it would reproduce v1.

### Step 5, two-level bootstrap (calls and seeds), Earnings-21 test
Generated by `scripts/collect_per_seed_errors.py` (per-seed per-clip errors from the v1 prediction cache, no decoding) and `scripts/analyze_two_level.py`; output in `results/v2_bootstrap/`. The "call-only" columns come from the same script with seeds held fixed, and reproduce the v1 intervals in `results/phase4/analysis.json` (for example H1 adjusted [-2.34, -1.03], H2 adjusted [-3.19, -0.04]). The v1 intervals are not replaced.


## primary

| test | est pp | call-only 95% CI | two-level 95% CI | call-only holm-adj CI | two-level holm-adj CI | two-level Holm sig (negative) | common-speech upper (two-level) |
|---|---:|---|---|---|---|---|---:|
| H1 | -1.70 | [-2.18, -1.20] | [-2.60, -0.90] | [-2.34, -1.03] | [-2.98, -0.62] | True |  |
| H2 | -0.92 | [-2.52, -0.08] | [-2.86, -0.05] | [-3.19, -0.04] | [-3.51, +0.01] | False |  |
| H4_N50 | +0.19 | [-0.06, +0.49] | [-0.39, +0.82] | [-0.11, +0.58] | [-0.55, +1.04] | False | +0.89 |
| H4_N10 | -0.10 | [-0.56, +0.39] | [-1.16, +1.19] | [-0.56, +0.39] | [-1.42, +1.58] | False | +1.34 |
| H4_N25 | -0.06 | [-0.34, +0.31] | [-1.26, +1.30] | [-0.37, +0.36] | [-1.45, +1.55] | False | +1.02 |
| H3 | +0.12 | [-0.16, +0.58] | [-0.57, +1.29] | [-0.19, +0.74] | [-0.57, +1.29] | False |  |

## sensitivity

| test | est pp | call-only 95% CI | two-level 95% CI | call-only holm-adj CI | two-level holm-adj CI | two-level Holm sig (negative) | common-speech upper (two-level) |
|---|---:|---|---|---|---|---|---:|
| Fm_N50 | +2.82 | [+0.70, +5.35] | [+0.41, +6.59] | [+0.51, +5.91] | [+0.18, +7.74] | False | +5.59 |
| Fm_N25 | +1.90 | [+0.52, +3.97] | [-0.23, +4.99] | [+0.42, +4.43] | [-0.43, +5.57] | False | +5.17 |
| Fm_N10 | +0.30 | [-0.45, +1.26] | [-1.09, +2.26] | [-0.45, +1.26] | [-1.09, +2.26] | False | +1.83 |

Reading, without changing any v1 rule:
- H1 stays significant when seed variation is included (two-level adjusted interval [-2.98, -0.62]).
- H2 no longer clears the preregistered rule under the two-level interval: adjusted [-3.51, +0.01], which includes zero at its upper end. The v1 call-only result, [-3.19, -0.04], was already marginal and mostly one clip; including seed variation removes it. H2 is therefore reported as: supported by the v1 rule, not supported once seed variation is included.
- H3 and H4 stay not supported. The H4 common-speech upper bounds at N = 10 and 25 exceed M = 1.0 pp under the two-level interval, so non-inferiority would not hold there either.
- The sensitivity contrast F_m minus B is positive (worse) at all three N, and the two-level intervals include zero at N = 10 and 25.

### Step 4b, second dev check on long train-pool turns (amendment 2)
100 turns above 30 s from the train-pool calls (never training examples; same calls as training clips). `results/v2_decoder_long_trainpool/selection.md`.

Dev clips: 100. 16 systems per decoder (A, B100 x5, C2 x5, D x5). Flag: hypothesis words > 1.6 x reference words.

| decoder | decodes | mean dev WER % | frozen A WER % | flagged clips (sum) | empty outputs | dropped by rule (i) |
|---|---:|---:|---:|---:|---:|---|
| seq | 16 | 12.63 | 14.19 | 0 | 0 | False |
| sil | 16 | 12.41 | 13.94 | 0 | 0 | False |
| v1 | 16 | 14.67 | 16.02 | 6 | 0 | False |

Mean dev WER by system and decoder (%):

| system   |   seq |   sil |    v1 |
|:---------|------:|------:|------:|
| A        | 14.19 | 13.94 | 16.02 |
| B100     |  9.54 |  9.13 |  9.85 |
| C2       | 14.09 | 13.92 | 16.84 |
| D        | 13.94 | 13.87 | 17.05 |

**Chosen by the rule: sil**

This check did contain long-turn duplication: v1 flagged 6 clips, the two alternatives none. By the preregistered rule, **sil** is the locked decoder; it replaces v1 for the v2 results. Earnings-21 test arms are re-decoded below.

### Step 4c, Earnings-21 test re-decoded with the locked decoder (sil): all arms, final
Same adapters as v1, no retraining; `scripts/decode_test_locked.py`, `scripts/collect_redecode_errors.py`, `scripts/analyze_two_level.py --input results/v2_bootstrap_sil/per_seed_errors.json`, `scripts/compare_decoders_test.py`. All 76 decodes (16 systems, five seeds each, A once) are complete; this block replaces the interim version committed earlier. The primary contrasts did not change when F_m and C were added. The v1 results above are unchanged.

System WER, v1 decoder against sil (mean over five seeds):

| system   |   v1_WER_% |   sil_WER_% |   diff_pp | v1_seed_range   | sil_seed_range   |   sil_flagged_clips_sum |
|:---------|-----------:|------------:|----------:|:----------------|:-----------------|------------------------:|
| A        |      15.65 |       15.81 |      0.16 | 15.65-15.65     | 15.81-15.81      |                       0 |
| B100     |       9.76 |       10.54 |      0.77 | 9.47-10.11      | 9.89-11.14       |                       3 |
| B10      |      11.47 |       12.21 |      0.74 | 10.51-12.39     | 11.34-13.37      |                       2 |
| B25      |      10.76 |       11.02 |      0.26 | 10.04-12.16     | 10.24-12.29      |                       0 |
| B50      |      10.07 |       10.66 |      0.6  | 9.76-10.43      | 9.93-11.13       |                       1 |
| C2       |      15.94 |       15.29 |     -0.66 | 15.05-16.20     | 15.25-15.34      |                       0 |
| C        |      16.03 |       16.35 |      0.32 | 15.92-16.13     | 16.19-16.43      |                       0 |
| D        |      15.02 |       15.26 |      0.24 | 14.97-15.11     | 15.21-15.33      |                       0 |
| E0       |      15.29 |       15.27 |     -0.02 | 15.06-16.11     | 15.24-15.34      |                       0 |
| E        |      15.41 |       15.32 |     -0.09 | 14.96-16.04     | 15.28-15.40      |                       0 |
| F10      |      11.37 |       11.27 |     -0.1  | 10.52-12.61     | 10.64-11.84      |                       0 |
| F25      |      10.7  |       10.89 |      0.18 | 9.92-12.60      | 10.05-11.55      |                       1 |
| F50      |      10.26 |       11    |      0.74 | 9.50-10.68      | 9.73-11.47       |                       2 |
| Fm10     |      11.77 |       10.88 |     -0.89 | 10.73-14.33     | 10.17-11.66      |                       0 |
| Fm25     |      12.66 |       10.82 |     -1.85 | 10.53-15.15     | 10.10-11.60      |                       2 |
| Fm50     |      12.88 |       10.83 |     -2.06 | 9.95-15.23      | 10.16-11.33      |                       4 |

Primary contrasts with sil (call-only is the preregistered rule; two-level is reported next to it):


## primary

| test | est pp | call-only 95% CI | two-level 95% CI | call-only holm-adj CI | two-level holm-adj CI | two-level Holm sig (negative) | common-speech upper (two-level) |
|---|---:|---|---|---|---|---|---:|
| H1 | -1.67 | [-2.44, -0.70] | [-2.97, -0.31] | [-2.63, -0.34] | [-3.49, +0.30] | False |  |
| H4_N10 | -0.94 | [-1.35, -0.62] | [-2.02, -0.06] | [-1.51, -0.54] | [-2.51, +0.21] | False | -0.04 |
| H3 | +0.05 | [-0.01, +0.10] | [-0.04, +0.13] | [-0.03, +0.11] | [-0.06, +0.16] | False |  |
| H4_N50 | +0.34 | [+0.04, +0.71] | [-0.44, +1.26] | [-0.03, +0.83] | [-0.61, +1.53] | False | +1.04 |
| H4_N25 | -0.13 | [-0.34, +0.09] | [-0.98, +0.70] | [-0.37, +0.13] | [-1.11, +0.84] | False | +0.50 |
| H2 | -0.03 | [-0.33, +0.28] | [-0.35, +0.28] | [-0.33, +0.28] | [-0.35, +0.28] | False |  |


Reading, stated without changing any rule:
- **H2 is gone under sil**: D minus C2 is -0.03 pp (call-only adjusted [-0.33, +0.28]). The v1 H2 effect came from C2 seeds that sil decodes without the large upward spread (C2 seed range 15.05 to 16.20 under v1, 15.25 to 15.34 under sil). This matches the earlier diagnosis that H2 was mostly a decoding artifact.
- **H3** stays null (+0.05 pp).
- **H1** is supported by the call-only rule (adjusted [-2.63, -0.34]) and not by the two-level interval (adjusted [-3.49, +0.30]).
- **H4 at N = 10**: F10 minus B10 is -0.94 pp, adjusted call-only [-1.51, -0.54], and the common-speech upper bound is -0.04 pp, so the preregistered rule would call H4 supported at N = 10 under sil. The two-level interval includes zero (adjusted [-2.51, +0.21]). At N = 25 and N = 50 H4 is not supported (-0.13, +0.34 pp), so H4 is not supported overall, as in v1.
- **Why N = 10 moved**: sil does not change F10 much (11.27 against 11.37 under v1) but raises B10 from 11.47 to 12.21. Under sil, every B budget is 0.3 to 0.8 pp worse than under v1 (B10 +0.74, B25 +0.26, B50 +0.60, B100 +0.77), while the synthetic-only arms and the frozen model barely move. sil also flagged some B and F clips (B100 3, B10 2, B50 1, F50 2, F25 1). The H4 contrasts therefore depend on the decoder, and the N = 10 result is not robust to that choice.

Sensitivity (F_m(N) minus B(N), matched exposure; not part of the Holm family):

| test | est pp | call-only 95% CI | two-level 95% CI | call-only holm-adj CI | two-level holm-adj CI | common-speech upper (two-level) |
|---|---:|---|---|---|---|---:|
| Fm_N10 | -1.34 | [-1.86, -0.88] | [-2.49, -0.36] | [-2.00, -0.78] | [-2.83, -0.17] | -0.46 |
| Fm_N25 | -0.20 | [-0.45, +0.06] | [-1.10, +0.74] | [-0.48, +0.10] | [-1.23, +0.90] | +0.67 |
| Fm_N50 | +0.17 | [-0.31, +0.92] | [-0.53, +1.24] | [-0.31, +0.92] | [-0.53, +1.24] | +0.30 |

- Under v1, F_m seed ranges were wide (Fm50 9.95 to 15.23). Under sil they are 10.16 to 11.33, so most of that spread was duplication. F_m(N = 10) beats B(N = 10) by 1.34 pp, and the two-level adjusted interval excludes zero. At N = 25 and N = 50 there is no difference.
- Arm C (naive template synthetic) is 16.35 under sil against 16.03 under v1, and worse than frozen A (15.81) under both. It does not help.
- sil flagged clips (hypothesis above 1.6 times reference words): Fm50 4, Fm25 2, B100 3, B10 2, F50 2, B50 1, F25 1, all others 0. sil is not free of duplication on these arms.


### Step 4d, clarifications and a post hoc sensitivity analysis (2026-12-11, owner decisions 1 and 2)

**Which contrast is H1.** H1 is WER(B at 100) minus WER(B at 10), as in PLAN.md section 2 and `primary["H1"] = ("B100", "B10")` in `scripts/analyze_two_level.py`. The label "H1 (F vs B, N=100 contrast)" used in the 2026-12-11 status report was wrong. It is not an F-versus-B contrast. The H1 rows in this file carry the correct definition and were not changed. Under sil the B means fall at every step (12.21, 11.02, 10.66, 10.54), so the monotonicity part of the H1 rule is met.

**Each B arm against frozen A (descriptive, unadjusted 95% intervals, not part of the Holm family).** Negative means better than A.

Under sil (A = 15.81):

| arm | est pp | call-only 95% CI | two-level 95% CI |
|---|---:|---|---|
| B10 | -3.60 | [-4.88, -2.31] | [-5.06, -2.03] |
| B25 | -4.79 | [-6.19, -3.37] | [-6.31, -3.27] |
| B50 | -5.15 | [-6.60, -3.68] | [-6.63, -3.63] |
| B100 | -5.27 | [-7.01, -3.44] | [-7.05, -3.38] |

Under v1 (A = 15.65), for comparison:

| arm | est pp | call-only 95% CI | two-level 95% CI |
|---|---:|---|---|
| B10 | -4.18 | [-5.39, -3.00] | [-5.58, -2.90] |
| B25 | -4.89 | [-6.40, -3.40] | [-6.58, -3.15] |
| B50 | -5.58 | [-7.04, -4.20] | [-7.06, -4.16] |
| B100 | -5.88 | [-7.47, -4.36] | [-7.46, -4.34] |

The H1 flatness check (B(100) minus A excludes zero) is met under both decoders. Under sil every B arm is 0.1 to 0.6 pp less improved over A than under v1 (B10 0.58, B25 0.10, B50 0.43, B100 0.61).

**Post hoc sensitivity: drop flagged clips.** Not preregistered. Every clip whose sil hypothesis has more than 1.6 times the reference words in ANY system or seed was dropped from ALL arms (4 clips: 538d5a997c1f5c47, cdcdc6b34c0bf300, 546120d96d389017, 167ec703caa608a7; 250 of 254 analysed). Same bootstrap, seeds and Holm family. Primary results above are unchanged; this is reported next to them. `scripts/analyze_two_level.py --drop-flagged-from results/v2_redecode_sil --out results/v2_bootstrap_sil_dropflagged`.

| test | est pp | call-only Holm-adj CI | two-level Holm-adj CI | common-speech upper (two-level) |
|---|---:|---|---|---:|
| H1 | -1.83 | [-2.45, -1.20] | [-2.97, -0.88] |  |
| H2 | -0.03 | [-0.34, +0.27] | [-0.35, +0.28] |  |
| H3 | +0.05 | [-0.02, +0.12] | [-0.06, +0.17] |  |
| H4_N10 | -0.72 | [-0.89, -0.52] | [-1.72, +0.23] | -0.01 |
| H4_N25 | -0.22 | [-0.44, -0.01] | [-1.14, +0.60] | +0.51 |
| H4_N50 | +0.21 | [-0.03, +0.49] | [-0.59, +1.20] | +1.06 |

Sensitivity (F_m(N) minus B(N)):

| test | est pp | call-only Holm-adj CI | two-level Holm-adj CI | common-speech upper (two-level) |
|---|---:|---|---|---:|
| Fm_N10 | -1.18 | [-1.53, -0.77] | [-2.16, -0.27] | -0.43 |
| Fm_N25 | -0.42 | [-0.68, -0.20] | [-1.38, +0.59] | +0.42 |
| Fm_N50 | -0.21 | [-0.45, +0.03] | [-0.69, +0.28] | +0.31 |

Reading, post hoc:
- **H4 at N = 10 survives the drop under the call-only rule**: -0.72 pp, adjusted [-0.89, -0.52], common-speech upper -0.01 pp. The estimate is smaller than with all clips (-0.94). The two-level adjusted interval still includes zero ([-1.72, +0.23]).
- **H4 at N = 25** becomes call-only significant after the drop (-0.22, adjusted [-0.44, -0.01]) and stays non-significant two-level. N = 50 stays null (+0.21). H4 therefore is not a clean N = 10 only result under this sensitivity, and it is not supported by the two-level rule at any N.
- **H1** is two-level significant after the drop (adjusted [-2.97, -0.88]). With the 4 clips in, its two-level adjusted interval included zero, so the two-level H1 result depends on those clips.
- **H2 and H3** are unchanged (null).
- **F_m at N = 10** stays two-level significant (-1.18 pp, adjusted [-2.16, -0.27]); N = 25 is call-only significant only; N = 50 is null.
- Only 4 of 254 clips are dropped, yet the H1 and H4 intervals move noticeably. I have not examined why beyond the flag itself.


### Step 8, Earnings-22 B-only replication (2026-12-12)

The Earnings-22 tests that depend on arm D (H2rep, H4m) were **not run**: the D matching check failed twice (0.359 and 0.309 against 0.147; PLAN.md section 13, 2026-12-11). What was run instead is the pre-specified B-only replication of the same section: 20 B adapters (N = 10, 25, 50, 100; seeds 11, 22, 33, 44, 55; 100 steps), and frozen A plus the 20 adapters decoded with the locked sil decoder on the Earnings-22 test partition (418 clips, 20 calls). Provenance: clean checkout at commit `4a66d58`, base model revision `973afd24965f72e36ca33b3055d56a652f456b4d` (checked against the revision loaded), recorded in every decode file. Analysis: `scripts/analyze_earnings22.py` (committed before training, self-test against the Earnings-21 outputs passing). Hypotheses, intervals and the post hoc analysis were fixed in the amendment before any result existed.

#### E22-H1 (preregistered, single test)

##### all test calls

B(100) minus B(10): -0.20 pp. Call-only 95% [-2.98, +3.06]; two-level 95% [-3.25, +3.55]. Seed-mean WER by N: 10: 18.02, 25: 17.40, 50: 16.69, 100: 17.82. Monotone: False. **Supported under the call-only rule: False**; two-level upper bound below zero: False.

##### each B arm against frozen A (descriptive, unadjusted 95%)

| arm | est pp | call-only 95% CI | two-level 95% CI |
|---|---:|---|---|
| B10_vs_A | -3.18 | [-4.86, -1.25] | [-5.06, -0.91] |
| B25_vs_A | -3.80 | [-5.92, -1.65] | [-6.25, -1.29] |
| B50_vs_A | -4.51 | [-6.99, -1.93] | [-7.21, -1.28] |
| B100_vs_A | -3.37 | [-6.54, +0.42] | [-6.62, +0.85] |

#### sensitivity: call 4461799 removed (19 calls)

##### E22-H1

B(100) minus B(10): +0.11 pp. Call-only 95% [-2.76, +3.30]; two-level 95% [-3.04, +3.84]. Seed-mean WER by N: 10: 18.11, 25: 17.71, 50: 17.05, 100: 18.22. Monotone: False. **Supported under the call-only rule: False**; two-level upper bound below zero: False.

##### B vs A

| arm | est pp | call-only 95% CI | two-level 95% CI |
|---|---:|---|---|
| B10_vs_A | -3.17 | [-5.00, -1.13] | [-5.16, -0.78] |
| B25_vs_A | -3.56 | [-5.76, -1.38] | [-6.13, -0.99] |
| B50_vs_A | -4.23 | [-6.71, -1.70] | [-6.95, -1.02] |
| B100_vs_A | -3.06 | [-6.27, +0.63] | [-6.35, +1.05] |

#### POST HOC (not preregistered): 39 flagged clips dropped from all arms (379 clips analysed)

##### E22-H1

B(100) minus B(10): -2.13 pp. Call-only 95% [-3.30, -0.93]; two-level 95% [-3.49, -0.55]. Seed-mean WER by N: 10: 16.34, 25: 14.58, 50: 13.88, 100: 14.21. Monotone: False. **Supported under the call-only rule: False**; two-level upper bound below zero: True.

##### B vs A

| arm | est pp | call-only 95% CI | two-level 95% CI |
|---|---:|---|---|
| B10_vs_A | -4.27 | [-5.68, -2.77] | [-5.77, -2.65] |
| B25_vs_A | -6.03 | [-7.67, -4.25] | [-7.75, -4.18] |
| B50_vs_A | -6.73 | [-8.49, -4.94] | [-8.55, -4.85] |
| B100_vs_A | -6.40 | [-8.43, -4.25] | [-8.48, -4.11] |

#### system WER and flags (descriptive; domain-turn WER has a low-n flag below 20 clips)

| system | overall WER % | seed range | domain-turn WER % | clips flagged above 1.6x (sum over seeds) |
|---|---:|---|---:|---:|
| A | 21.20 | 21.20-21.20 | 21.73 | 0 |
| B10 | 18.02 | 16.74-19.12 | 17.32 | 25 |
| B100 | 17.82 | 16.11-19.27 | 12.99 | 43 |
| B25 | 17.40 | 16.05-18.85 | 14.56 | 39 |
| B50 | 16.69 | 15.25-19.10 | 14.61 | 37 |

Reading, stated without changing any rule:
- **E22-H1 is not supported.** B(100) minus B(10) is -0.20 pp with a call-only 95% interval of [-2.98, +3.06], and the seed-mean WER does not fall at every step (10: 18.02, 25: 17.40, 50: 16.69, 100: 17.82). B(50) is the lowest and B(100) is worse than B(50). On Earnings-21 the same test was supported under v1 and under sil with the call-only rule. The intervals are wide (about 6 pp across) because there are 20 calls and a few clips carry large errors.
- **Each B arm against frozen A (descriptive).** B(10), B(25) and B(50) are 3.2, 3.8 and 4.5 pp better than A, intervals excluding zero. B(100) is 3.4 pp better but its interval includes zero ([-6.54, +0.42]), which by the Earnings-21 flatness definition (B(100) minus A includes zero) would call the curve flat. Frozen A is 21.20% here against 15.81% on Earnings-21.
- **Duplication and repetition are much more common here.** Frozen A has no flagged clip. The B decodes flag 25, 39, 37 and 43 clip decodes (N = 10, 25, 50, 100; summed over 5 seeds), 39 distinct clips in all. They are concentrated: call 4469836 accounts for 41 of the flagged decodes, and one 10-word reference (a short, disfluent turn) is flagged in 20 of 20 B decodes. The examples I read are repetition loops ("let me... let me... let me...") with hypotheses of 20 to 24 times the reference length. I did not investigate the cause.
- **Post hoc, labelled as such.** Dropping the 39 flagged clips from all arms moves B(100) minus B(10) to -2.13 pp (call-only 95% [-3.30, -0.93]), but the means still do not fall at every step (25: 14.58, 50: 13.88, 100: 14.21), so the preregistered rule would still not be met. The result is sensitive to those 39 clips, which are 9% of the test set.
- **Sensitivity without call 4461799** changes nothing material (E22-H1 +0.11 pp, not supported).
- Domain-turn WER (50 domain clips) is descriptive only and enters no rule.


### Step 9, EXPLORATORY: decoding loops (2026-12-12)

**Everything in this step is exploratory.** It was planned in a dated note in PLAN.md before it ran, but it is not a preregistered test, no model was trained, and it changes none of the confirmatory results above (Earnings-21 v1 and v2, and Step 8 for Earnings-22). It stops here, as planned.

#### Part a: description of the looping from existing sil decodes

#### Earnings-21 test (254 clips, 76 decodes)

##### a(i) flagged-decode rate by arm and N (flagged decodes / all decodes of that arm)

| system | decodes | flagged decodes | rate | distinct clips ever flagged |
|---|---:|---:|---:|---:|
| A | 254 | 0 | 0.00% | 0 |
| B10 | 1270 | 2 | 0.16% | 2 |
| B25 | 1270 | 0 | 0.00% | 0 |
| B50 | 1270 | 1 | 0.08% | 1 |
| B100 | 1270 | 3 | 0.24% | 1 |
| C | 1270 | 0 | 0.00% | 0 |
| C2 | 1270 | 0 | 0.00% | 0 |
| D | 1270 | 0 | 0.00% | 0 |
| E | 1270 | 0 | 0.00% | 0 |
| E0 | 1270 | 0 | 0.00% | 0 |
| F10 | 1270 | 0 | 0.00% | 0 |
| Fm10 | 1270 | 0 | 0.00% | 0 |
| F25 | 1270 | 1 | 0.08% | 1 |
| Fm25 | 1270 | 2 | 0.16% | 2 |
| F50 | 1270 | 2 | 0.16% | 1 |
| Fm50 | 1270 | 4 | 0.31% | 1 |

##### a(ii) by clip duration (flagged decodes / decodes, by system group)

| group | clips | A | B10 | B25 | B50 | B100 | all other arms |
|---|---:|---|---|---|---|---|---|
| under 5 s | 0 | | | | | | |
| 5 to 30 s | 123 | 0.0% (0/123) | 0.3% (2/615) | 0.0% (0/615) | 0.0% (0/615) | 0.0% (0/615) | 0.0% (1/6765) |
| over 30 s | 131 | 0.0% (0/131) | 0.0% (0/655) | 0.0% (0/655) | 0.2% (1/655) | 0.5% (3/655) | 0.1% (8/7205) |

##### a(iii) by reference type (flagged decodes / decodes, by system group)

| group | clips | A | B10 | B25 | B50 | B100 | all other arms |
|---|---:|---|---|---|---|---|---|
| short disfluent (<=15 words) | 1 | 0.0% (0/1) | 0.0% (0/5) | 0.0% (0/5) | 0.0% (0/5) | 0.0% (0/5) | 0.0% (0/55) |
| short fluent (<=15 words) | 3 | 0.0% (0/3) | 0.0% (0/15) | 0.0% (0/15) | 0.0% (0/15) | 0.0% (0/15) | 0.0% (0/165) |
| longer (>15 words) | 250 | 0.0% (0/250) | 0.2% (2/1250) | 0.0% (0/1250) | 0.1% (1/1250) | 0.2% (3/1250) | 0.1% (9/13750) |

##### a(iv) clip duration (s): train-pool short clips against test clips

| set | n | mean | p10 | p25 | median | p75 | p90 | max | share over 30 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train_pool_short | 216 | 16.8 | 6.2 | 8.7 | 16.9 | 23.9 | 28.3 | 30.0 | 0.0% |
| test | 254 | 51.4 | 7.7 | 16.8 | 31.4 | 73.7 | 112.4 | 296.1 | 51.6% |

#### Earnings-22 test (418 clips, 21 decodes)

##### a(i) flagged-decode rate by arm and N (flagged decodes / all decodes of that arm)

| system | decodes | flagged decodes | rate | distinct clips ever flagged |
|---|---:|---:|---:|---:|
| A | 418 | 0 | 0.00% | 0 |
| B10 | 2090 | 25 | 1.20% | 10 |
| B25 | 2090 | 39 | 1.87% | 21 |
| B50 | 2090 | 37 | 1.77% | 19 |
| B100 | 2090 | 43 | 2.06% | 20 |

##### a(ii) by clip duration (flagged decodes / decodes, by system group)

| group | clips | A | B10 | B25 | B50 | B100 | all other arms |
|---|---:|---|---|---|---|---|---|
| under 5 s | 0 | | | | | | |
| 5 to 30 s | 191 | 0.0% (0/191) | 1.2% (11/955) | 0.9% (9/955) | 1.0% (10/955) | 0.7% (7/955) | n/a |
| over 30 s | 227 | 0.0% (0/227) | 1.2% (14/1135) | 2.6% (30/1135) | 2.4% (27/1135) | 3.2% (36/1135) | n/a |

##### a(iii) by reference type (flagged decodes / decodes, by system group)

| group | clips | A | B10 | B25 | B50 | B100 | all other arms |
|---|---:|---|---|---|---|---|---|
| short disfluent (<=15 words) | 7 | 0.0% (0/7) | 28.6% (10/35) | 20.0% (7/35) | 17.1% (6/35) | 5.7% (2/35) | n/a |
| short fluent (<=15 words) | 8 | 0.0% (0/8) | 0.0% (0/40) | 0.0% (0/40) | 0.0% (0/40) | 0.0% (0/40) | n/a |
| longer (>15 words) | 403 | 0.0% (0/403) | 0.7% (15/2015) | 1.6% (32/2015) | 1.5% (31/2015) | 2.0% (41/2015) | n/a |

##### a(iv) clip duration (s): train-pool short clips against test clips

| set | n | mean | p10 | p25 | median | p75 | p90 | max | share over 30 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train_pool_short | 201 | 14.9 | 6.4 | 8.4 | 14.8 | 20.4 | 24.7 | 29.8 | 0.0% |
| test | 418 | 52.8 | 7.5 | 17.2 | 34.1 | 67.9 | 119.7 | 271.9 | 54.3% |


The duration table is the main structural fact: training clips are all 30 s or shorter (median about 15 s), while 52% of Earnings-21 test clips and 54% of Earnings-22 test clips are longer than 30 s. I have not tested whether this mismatch causes the looping.

#### Part b: one fixed decode-time guard (compression-ratio fallback, decoder `silfb`)

Rule fixed before running: per decoded segment, if the gzip compression ratio of the greedy text is above 2.4, re-decode by sampling at temperature 0.2, 0.4, 0.6, 0.8, 1.0 (seed 20261212 before each attempt), take the first result at or below 2.4, otherwise keep the temperature 1.0 result. Nothing was tuned. Applied to frozen A and B(10, 25, 50, 100) at five seeds (the arms that enter H1 and the B-versus-A contrasts), on both test sets, from a clean checkout at commit `72df715` with base-model revision `973afd24` (recorded in every file). The other Earnings-21 arms (C, C2, D, E, E0, F, F_m) were not re-decoded with the guard. Analysis: `scripts/analyze_earnings22.py` (same code as Step 8; `--manifest` selects the corpus).

How often the guard fired (segments triggered / segments decoded, and segments where all temperatures failed):

| corpus | A | B10 | B25 | B50 | B100 |
|---|---|---|---|---|---|
| Earnings-21 | 0/596 | 4/2980 | 0/2980 | 2/2980 | 4/2980 |
| Earnings-22 | 0/994 | 20/4970 | 37/4970 | 34/4970 | 57/4970 |

Exhausted (kept the temperature 1.0 result): Earnings-21 0, Earnings-22 4 (B10 3, B25 1).

H1 (B(100) minus B(10)), confirmatory sil decode against the same with the guard (call-only 95% interval is the rule; seed-mean WER at N = 10 / 25 / 50 / 100):

| corpus, decoder | est pp | call-only 95% | two-level 95% | seed-mean WER | rule met |
|---|---:|---|---|---|---|
| Earnings-21, confirmatory sil | -1.67 | [-2.44, -0.70] | [-2.97, -0.31] | 12.21 / 11.02 / 10.66 / 10.54 | True |
| Earnings-21, EXPLORATORY guard | -1.79 | [-2.24, -1.33] | [-2.62, -1.06] | 11.97 / 11.02 / 10.57 / 10.17 | True |
| Earnings-22, confirmatory sil | -0.20 | [-2.98, +3.06] | [-3.25, +3.55] | 18.02 / 17.40 / 16.69 / 17.82 | False |
| Earnings-22, EXPLORATORY guard | -3.21 | [-4.32, -2.35] | [-4.60, -2.16] | 16.99 / 15.14 / 14.29 / 13.78 | True |

Each B arm minus frozen A, two-level estimate in pp at N = 10 / 25 / 50 / 100 (intervals in the files under `results/v2_exploratory_fallback/analysis_*`):
- Earnings-21, guard: -3.84 / -4.79 / -5.24 / -5.63; flagged clips (above 1.6x, summed over seeds): 0 / 0 / 0 / 0.
- Earnings-22, confirmatory sil: -3.18 / -3.80 / -4.51 / -3.37; flagged 25 / 39 / 37 / 43.
- Earnings-22, guard: -4.21 / -6.06 / -6.90 / -7.41; flagged 18 / 14 / 12 / 7. The call-only intervals for all four arms exclude zero; B(100) minus A was [-9.16, -5.54] with the guard, and included zero in the confirmatory decode.

Reading, exploratory:
- **On Earnings-22 the guard reverses the E22-H1 verdict.** With it, B(100) minus B(10) is -3.21 pp, the means fall at every step and the rule is met. Without it (the preregistered decode), the rule was not met and B(100) was worse than B(50). The confirmatory result is unchanged and remains the record; this shows that, on Earnings-22, the not-supported verdict depended on the repetition loops in the B decodes. The post hoc drop-flagged analysis in Step 8 pointed the same way but still failed monotonicity; the guard recovers text instead of excluding clips.
- **On Earnings-21 the guard barely acts** (10 of 12516 segments triggered, none exhausted), and H1 is -1.79 pp against -1.67 pp confirmatory, with no change in the verdict. The Earnings-21 v2 conclusions are therefore not sensitive to this guard.
- **Frozen A is never triggered** on either corpus, so A's decode is identical to the confirmatory one and the guard changes only the adapted arms' decodes.
- **What this does and does not show.** The guard is one fixed rule, applied once, not selected among alternatives, and it uses sampling (temperatures up to 1.0), so its output for a triggered segment is one seeded sample. The Earnings-22 gain is large (B(100) WER 17.82% to 13.78%). I did not investigate why the adapted models loop on Earnings-22 and rarely on Earnings-21 beyond the descriptions in part a; the duration mismatch and the short disfluent references are associations, not shown causes. It does not show that the adapters are better than the confirmatory numbers say for any reason other than decoding.


## v2 final summary (written 2026-12-12)

This section summarises the v2 work. It quotes numbers from the v2 blocks above (Steps 4 to 9), which cite the artifacts under `results/`. Nothing in the v1 record or in Steps 4 to 8 was changed to write it. Each part carries one label:

- **Confirmatory:** the rule and the analysis were written in `PLAN.md` before the result existed.
- **Post hoc:** computed after seeing results, reported next to the confirmatory numbers and never in place of them.
- **Exploratory:** planned in a dated note before it ran, but not a preregistered test.

| Part | Label | Verdict |
|---|---|---|
| Earnings-21, v1 decoder (v1 record) | confirmatory | H1 supported; H2 supported by the v1 rule, mostly one clip; H3 and H4 not supported |
| Earnings-21, locked sil decoder, call-only rule | confirmatory (v2 preregistration) | H1 supported; H2 gone; H3 null; H4 supported at N = 10 only, not overall; decoder-dependent |
| Earnings-21, two-level intervals | confirmatory, reported next to call-only | H1 and H4 at N = 10 do not clear it under sil |
| Earnings-21, drop 4 flagged clips | post hoc | H4 at N = 10 survives call-only; H1 two-level becomes significant |
| Earnings-22, arm D matching check | confirmatory (stop rule) | failed twice (0.359, then 0.309; limit 0.147); H2 and H4 replications not run |
| Earnings-22, B-only replication (E22-H1) | confirmatory | not supported |
| Earnings-22, compression-ratio guard | exploratory | verdict reverses on Earnings-22; barely acts on Earnings-21 |
| Cause of the decode looping | not established | see the last part of this section |

### Earnings-21 v1 (confirmatory, unchanged)
The question: can synthetic speech matched to real recordings make a Whisper-small LoRA adapter beat one trained on the real clips alone, on unseen calls. On the sealed test partition (11 calls, 254 turns), with the v1 decoder (30 s chunks, 5 s stride): H1 supported (B(100) minus B(10) -1.70 pp, adjusted [-2.34, -1.03]); H2 supported by the preregistered rule but mostly one clip (-0.92 pp, adjusted [-3.19, -0.04]); H3 not supported (+0.12 pp); H4 not supported at any budget (F minus B -0.10, -0.06 and +0.19 pp at N = 10, 25, 50). The v1 sections above are the record. Including seed variation (two-level, Step 5) keeps H1 significant (adjusted [-2.98, -0.62]) and removes H2 (adjusted [-3.51, +0.01]).

### Earnings-21 v2 with the locked sil decoder (confirmatory, v2 amendments)
- **Why the decoder changed.** The chunked v1 decoder sometimes emits a long turn twice. Candidate decoders were compared on dev by a rule written before looking; the first dev set held no long turns and selected v1, so a second dev check on long train-pool turns was added by amendment. On those turns v1 flagged 6 clips above 1.6 times reference length and the sequential and silence-segmented decoders flagged none, so the silence-segmented decoder (sil) was locked. All 76 test decodes were then redone with the same adapters and no retraining.
- **Company grouping.** The 44 Earnings-21 calls come from 44 distinct companies, so no company is on both sides of any split.
- **Primary contrasts under sil** (pp; adjusted intervals; call-only is the preregistered rule, two-level is reported next to it):

| Test | Estimate | Call-only adjusted | Two-level adjusted |
|---|---:|---|---|
| H1, B(100) minus B(10) | -1.67 | [-2.63, -0.34] | [-3.49, +0.30] |
| H2, D minus C2 | -0.03 | [-0.33, +0.28] | [-0.35, +0.28] |
| H3, E minus E0 | +0.05 | [-0.03, +0.11] | [-0.06, +0.16] |
| H4, N = 10 | -0.94 | [-1.51, -0.54] | [-2.51, +0.21] |
| H4, N = 25 | -0.13 | [-0.37, +0.13] | [-1.11, +0.84] |
| H4, N = 50 | +0.34 | [-0.03, +0.83] | [-0.61, +1.53] |

  H2 disappears: the v1 effect came from C2 seeds that duplicated text. H4 at N = 10 passes the call-only rule (common-speech upper bound -0.04 pp) but not the two-level interval, and fails at N = 25 and 50, so H4 is not supported overall. The N = 10 result depends on the decoder: sil leaves F(10) nearly unchanged (11.27% against 11.37%) but makes every B arm 0.3 to 0.8 pp worse. The matched-exposure sensitivity (F_m minus B) was worse than B under v1 (+0.30, +1.90, +2.82 pp) and is better at N = 10 under sil (-1.34 pp, two-level adjusted [-2.83, -0.17]) and null at N = 25 and 50. Each B arm beats frozen A under both decoders (sil: -3.60, -4.79, -5.15 and -5.27 pp at N = 10, 25, 50, 100).
- **Post hoc: drop the 4 flagged clips from all arms** (Step 4d). H4 at N = 10 survives the call-only rule (-0.72 pp, adjusted [-0.89, -0.52]) but not the two-level interval; H4 at N = 25 also becomes call-only significant (-0.22 pp); H1 becomes significant under the two-level interval (adjusted [-2.97, -0.88]). H2 and H3 stay null. The two-level results for H1 and H4 therefore depend on 4 clips out of 254.

### Earnings-22, arm D matching check (confirmatory stop rule)
The Earnings-22 split was locked before any training (ticker-grouped; 9 train-pool, 4 dev and 20 test calls). The D matching check requires the silence-fraction |Cliff's delta| between the D corpus and real train-pool clips to be below 0.147. It failed twice: 0.359 with the Earnings-21 generator, and 0.309 with one pre-declared revision (generator revision 2) written in `PLAN.md` before it ran. By the stop rule the generator was not changed further, and the Earnings-22 tests that depend on D (H2 replication, matched-exposure H4) were **not run**. Both attempts and both diagnoses are in `PLAN.md` and `results/earnings22/`. Finding about these two corpora and this generator: the pauses Edge-TTS speech already contains take about 0.075 of a clip, which equals the whole silence fraction of real Earnings-22 speech (0.074), so inserting pauses cannot match it. Earnings-21 passed because its real clips contain more silence (median 0.122). This is not a general statement about pause-matched synthesis.

### Earnings-22 B-only replication (confirmatory, pre-specified)
Twenty B adapters (N = 10, 25, 50, 100; seeds 11 to 55) and frozen A on 418 test clips from 20 calls, sil decoder, pinned base-model revision, clean checkout (Step 8). **E22-H1 is not supported**: B(100) minus B(10) is -0.20 pp, call-only 95% [-2.98, +3.06], and the means do not fall at every step (18.02, 17.40, 16.69, 17.82%). B(10), B(25) and B(50) beat frozen A (21.20%) by 3.2, 3.8 and 4.5 pp with intervals that exclude zero; B(100) minus A is -3.4 pp with an interval that includes zero. Frozen A has no flagged clip; the B decodes flag 25, 39, 37 and 43 clip decodes at N = 10, 25, 50, 100, concentrated in a few calls and clips. The post hoc drop of the 39 flagged clips still does not give monotone means.

### Exploratory: decode looping and a compression-ratio guard (Step 9)
- **Description (existing decodes).** On Earnings-21 looping is rare (0 to 0.24% of decodes per B arm). On Earnings-22 it is 1.2 to 2.1% per B arm, higher for clips over 30 s at N of 25 or more, and highest for short disfluent references (7 clips; B10 flagged on 28.6% of their decodes). All training clips are 30 s or shorter; 52% of Earnings-21 and 54% of Earnings-22 test clips are longer.
- **Guard.** One fixed rule, chosen before running and not tuned: Whisper's compression-ratio fallback (ratio above 2.4, then sampling at temperatures 0.2 to 1.0, fixed seed), applied per segment to frozen A and the B arms on both test sets. **On Earnings-22 the verdict reverses**: E22-H1 becomes -3.21 pp (call-only [-4.32, -2.35], two-level [-4.60, -2.16]), the means fall at every step (16.99, 15.14, 14.29, 13.78%), and every B arm, including B(100), beats A with an interval that excludes zero. **On Earnings-21 it barely acts** (10 of 11,920 B segments triggered, none exhausted; H1 -1.79 pp against -1.67 pp). The guard never triggers on frozen A. The guard was applied only to A and the B arms; the other Earnings-21 arms were not re-decoded with it.

### What is and is not established
- **Established by the confirmatory record:** real-only data efficiency (H1) holds on Earnings-21 under both decoders with the call-only rule; no version of the synthetic-speech hypotheses (H2, H3, H4) is supported overall on Earnings-21; the D matching gate fails on Earnings-22 and the D-dependent replication was not run; E22-H1 is not supported under the preregistered decode.
- **Decoder dependence.** Several verdicts move with the decoder or with a handful of clips: H2 (v1 only), H4 at N = 10 (sil, call-only only), the two-level H1 result, and E22-H1 (reversed by the guard). Differences of this kind should not be read as stable findings.
- **The cause of the looping is not established.** I did not investigate why the adapted models loop on Earnings-22 and rarely on Earnings-21. The training-clip duration mismatch and the short disfluent references are associations in the descriptions above, not shown causes, and no experiment here separates them from other explanations. Nor does the guard result show that the adapters are better than the confirmatory numbers say for any reason other than how they were decoded.
- **Limits that carry over.** 11 Earnings-21 and 20 Earnings-22 test calls are few clusters, so small effects are not detectable and the nulls mean "no effect found at this size". One TTS vendor and one base model (Whisper-small). The Earnings-21 base-model revision was not logged at training time; norgate's cache held a single snapshot (`973afd24`, the model repo's head) from before the first run, so that revision was very likely used, but it is an inference. The Earnings-22 runs log it. Domain-term WER is descriptive only on both corpora.
