# Synthetic speech didn't help, and two decoding problems almost fooled me

All numbers below come from `RESULTS.md` in this folder, which cites the artifacts under `results/`. WER differences are in percentage points (pp); negative means better. Three labels are used. *Confirmatory* means the rule and the analysis were written in `PLAN.md` before the result existed. *Post hoc* means computed after seeing results. *Exploratory* means planned in a dated note before it ran, but not a preregistered test.

## The question

If you have only a few real, labeled clips of in-domain speech, can synthetic speech matched to the real recordings make a Whisper-small LoRA adapter better than one trained on the real clips alone? The domain was earnings calls, and the synthetic speech came from one text-to-speech vendor with pauses sampled from the real pause distribution. I trained on 10, 25, 50 or 100 real clips, with and without synthetic clips added, and tested on calls the adapters had never seen (Earnings-21: 11 calls, 254 turns). The plan was locked on 2026-12-08 with four hypotheses: H1, real-only adapters improve as real clips increase; H2, pause-matched synthetic speech beats naive synthetic speech; H3, a classifier that selects synthetic clips beats keeping all of them; H4, real plus synthetic beats real-only at 50 clips or fewer.

## The null result under the original decoder (confirmatory)

These are the Earnings-21 numbers under the original chunked decoder, the one used for the preregistered v1 analysis. The final numbers, under the locked decoder, are further down. H1 held. Test WER fell from 11.47% at 10 clips to 9.76% at 100 clips, against 15.65% for the frozen model. B(100) minus B(10) was -1.70 pp, Holm-adjusted interval [-2.34, -1.03].

H4 did not. Adding synthetic speech changed WER by -0.10, -0.06 and +0.19 pp at 10, 25 and 50 clips, with adjusted intervals [-0.56, +0.39], [-0.37, +0.36] and [-0.11, +0.58]. All include zero. H3 did not either: +0.12 pp, [-0.19, +0.74]. A sensitivity analysis that matched the real-clip training exposure found the mixed arm worse (+0.30, +1.90 and +2.82 pp, 95% intervals [-0.45, +1.26], [+0.52, +3.97] and [+0.70, +5.35]). With 11 test calls, small effects are not detectable: this is "no effect found at this size", not "no effect".

## The first problem: a decoder that duplicated text (confirmatory)

H2 looked like a win. Pause-matched synthetic minus naive synthetic was -0.92 pp, adjusted [-3.19, -0.04], which met the preregistered rule. On the dev calls the same contrast was +0.19 pp, and the effect was mostly one clip.

The cause was the decoder. Long turns were transcribed in 30-second chunks, and the chunked decoder sometimes emitted a turn twice. Naive-synthetic WER ranged from 15.05% to 16.20% across five seeds, and that spread made the comparison look favorable.

I fixed it with a rule written before I looked: compare candidate decoders on dev, drop any whose frozen-model WER is more than 1.0 pp worse (a guard against avoiding duplication by dropping speech), then prefer the fewest clips whose output is over 1.6 times the reference length. The first dev set held no long turns, so the rule kept the old decoder. That was a blind spot in the test, not in the rule. A second check on long training-pool turns, added by dated amendment, found the old decoder flagged 6 clips and the two alternatives none. I locked a silence-segmented decoder (it cuts at the quietest point in the last 6 seconds of each 30-second window) and redid all 76 test decodes with the same adapters and no retraining.

Under the new decoder H2 disappeared: -0.03 pp, adjusted [-0.33, +0.28], and the naive-synthetic seeds tightened to 15.25% to 15.34%. I also added a two-level bootstrap that resamples calls and then each arm's five seeds, reported beside the call-only intervals. Under it the old H2 interval, [-3.19, -0.04] call-only, had been [-3.51, +0.01].

## Final Earnings-21 results (locked decoder)

These are the study's final Earnings-21 numbers (confirmatory: the locked-decoder re-decode under the v2 amendments; call-only is the preregistered rule and the two-level interval is reported beside it). Frozen WER is 15.81%. Real-only WER is 12.21%, 11.02%, 10.66% and 10.54% at 10, 25, 50 and 100 clips. Each beats the frozen model (descriptive 95% intervals):

| Arm | B minus frozen | Call-only | Two-level |
|---|---:|---|---|
| 10 clips | -3.60 pp | [-4.88, -2.31] | [-5.06, -2.03] |
| 25 clips | -4.79 pp | [-6.19, -3.37] | [-6.31, -3.27] |
| 50 clips | -5.15 pp | [-6.60, -3.68] | [-6.63, -3.63] |
| 100 clips | -5.27 pp | [-7.01, -3.44] | [-7.05, -3.38] |

The hypothesis tests, with Holm-adjusted intervals:

| Test | Estimate | Call-only | Two-level |
|---|---:|---|---|
| H1, B(100) minus B(10) | -1.67 pp | [-2.63, -0.34] | [-3.49, +0.30] |
| H3, E minus E0 | +0.05 pp | [-0.03, +0.11] | [-0.06, +0.16] |
| H4, 10 clips | -0.94 pp | [-1.51, -0.54] | [-2.51, +0.21] |
| H4, 25 clips | -0.13 pp | [-0.37, +0.13] | [-1.11, +0.84] |
| H4, 50 clips | +0.34 pp | [-0.03, +0.83] | [-0.61, +1.53] |

H1 is supported by the call-only rule but not by the two-level interval. H3 is null. H4 passes the call-only rule at 10 clips only and fails the two-level interval there, so it is not supported overall. The 10-clip result depends on the decoder: the new decoder barely moved the mixed arm (11.27% against 11.37%) and made every real-only arm 0.3 to 0.8 pp worse. A post hoc check dropping the four clips flagged for duplication from every arm keeps H4 at 10 clips call-only significant (-0.72 pp, [-0.89, -0.52]) and makes the two-level H1 interval exclude zero ([-2.97, -0.88]). Verdicts that turn on a handful of clips are not stable findings.

## The second problem: a replication that failed, and adapter loops

I planned to replicate on Earnings-22 with a ticker-grouped split locked before any training (20 test calls). The pause-matched synthetic arm first had to pass a matching check: the silence-fraction distance to real clips below 0.147. It failed twice, at 0.359 and then 0.309 after one pre-declared generator revision. By the stop rule I did not tune further, and the synthetic-dependent tests were not run. The finding is narrow: the pauses the synthesis already contains take about 0.075 of a clip, which equals the whole silence fraction of real Earnings-22 speech (0.074), so inserting more cannot match it.

I replicated only the part that needs no synthetic speech, with the analysis committed first: twenty real-only adapters and the frozen model on 418 test clips. The preregistered test, E22-H1 (B(100) minus B(10)), was not supported (confirmatory): -0.20 pp, call-only 95% [-2.98, +3.06], and the means did not fall at every step (18.02%, 17.40%, 16.69%, 17.82%). The 10, 25 and 50 clip adapters beat the frozen model (21.20%) by 3.18, 3.80 and 4.51 pp, with intervals [-4.86, -1.25], [-5.92, -1.65] and [-6.99, -1.93]. B(100) minus frozen was -3.37 pp, [-6.54, +0.42], which includes zero.

The decodes showed why this was fragile. The real-only adapters produced repetition loops, such as "let me, let me, let me", in 25, 39, 37 and 43 clip decodes at 10, 25, 50 and 100 clips, concentrated in a few calls and clips. The frozen model had none. Dropping the 39 affected clips (post hoc) moved H1 to -2.13 pp, [-3.30, -0.93], but the means still did not fall at every step.

## A guard that removes the loops (exploratory)

I then tried one decode-time guard, chosen before running and not tuned: if a decoded segment has a gzip compression ratio above 2.4, re-decode it by sampling at temperatures 0.2 to 1.0 with a fixed seed. I applied it to the frozen model and the real-only arms on both test sets, with no new training. This is exploratory and changes none of the numbers above.

On Earnings-22 the verdict reverses. E22-H1 becomes -3.21 pp, call-only [-4.32, -2.35], two-level [-4.60, -2.16], with means of 16.99%, 15.14%, 14.29% and 13.78%. B(100) minus frozen becomes -7.41 pp, call-only [-9.16, -5.54]. On Earnings-21 the guard barely acts: it triggered on 10 of 11,920 adapter segments, none exhausted, and H1 went from -1.67 pp to -1.79 pp, [-2.24, -1.33]. It never triggered on the frozen model.

What this does not show is why the adapters loop. They loop on Earnings-22 and rarely on Earnings-21 (0 to 0.24% of decodes against 1.2 to 2.1%). Every training clip is 30 seconds or shorter, while 52% of Earnings-21 and 54% of Earnings-22 test clips are longer. Loops are also most common on short, disfluent references: 7 such clips, with 28.6% of the 10-clip adapter's decodes flagged. These are associations. No experiment here separates them from other explanations, and the cause of the looping is not established.

## What is next

A causal test of the looping. Hold the text, the clip count and the seeds fixed and vary one thing at a time: the duration distribution of the training clips (including clips over 30 seconds), whether short disfluent turns are in the training set, and the training length. Then count loops with the same 1.6 times length flag, before and after the guard, on both corpora. If the looping moves with one factor, that factor is a candidate cause.
