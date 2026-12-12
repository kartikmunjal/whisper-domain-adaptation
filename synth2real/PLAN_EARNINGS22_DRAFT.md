# DRAFT: Earnings-22 replication of H2 and the matched-exposure H4

Status: APPROVED by the owner 2026-12-10 (coverage 0.95, duplication flag 1.6, 40 adapters, transcripts-manifests-WER only); the binding amendment is PLAN.md section 13, entry "v2 preregistration". Nothing run. This file is the supporting scope. Written 2026-12-10 for owner review. It is a proposal to append to section 13 of PLAN.md once approved. No Earnings-22 audio has been downloaded to the repo and no model has touched Earnings-22.

Every number below comes from `synth2real/results/earnings22_scoping/scope.json`, produced by `synth2real/data_prep/scope_earnings22.py` against `revdotcom/speech-datasets` at revision `c05ab6fd8b4b627d123c922a22a39e993dd37635`.

## 1. Why a replication, and what it can and cannot show

- H2 (D minus C2) was supported by the preregistered rule on Earnings-21, but about 0.75 of the 0.92 pp effect comes from one clip in four C2 seeds, where chunked decoding emitted a long turn twice. Without that clip the effect is -0.17 pp [-0.32, -0.06]. A replication on different calls is the direct test of whether H2 is real.
- H4 failed on Earnings-21 as preregistered (real exposure differs between F and B). The matched-exposure version (F_m, 200 steps) was run as a sensitivity analysis and was worse than B. A replication asks whether that holds on other calls.
- Neither is a confirmation of the Earnings-21 result by the same data. Earnings-22 is a different source population (125 calls, 115 tickers, 27 countries, 118.9 h, many non-US speakers). A different result there is a finding about transfer, not necessarily about the original effect.

## 2. Licence (clause-level, not paraphrased beyond its text)

- Transcripts and metadata: `earnings22/LICENSE.md` in the Rev repository states CC BY-SA 4.0 for the dataset. Attribution as for Earnings-21 (Del Rio et al.) plus the Earnings-22 citation. Status: Source-corroborated (read from the pinned revision).
- Audio: the same repository holds the mp3 files under `earnings22/media/`. The licence file read does not separately address the audio. The Hugging Face mirrors checked (`distil-whisper/earnings22`, `revdotcom/earnings22`) carry no licence tag in their API metadata. Status for audio: Not verifiable from what was retrieved. Consequence: audio is never published (already the rule), transcripts and manifests only, and the owner should confirm audio terms with Rev before any release that includes anything derived from audio beyond WER tables.

## 3. Alignment and usable calls

The `.nlp` references carry per-token timestamps for only some tokens. Coverage per call ranges from about 0.02 to 0.99. A turn can only be cut from audio where its boundaries are timed, so call-level timestamp coverage is the usability criterion. Two further criteria are fixed in the script: non-monotone timestamp fraction at most 0.005, and last-timestamp overrun against audio length at most 5.0 s.

Turn eligibility is the Earnings-21 rule unchanged: 5 to 300 s, at least 8 words. Domain turns use the same 45-term list.

| min ts coverage | usable calls | usable tickers | eligible turns | short turns (5-30 s) | domain turns | test calls, median (min-max) of 20 ticker-grouped partitions | test domain turns, median |
|---:|---:|---:|---:|---:|---:|---|---:|
| 0.95 | 34 | 34 | 1205 | 609 | 78 | 17 [14, 25] | 41 |
| 0.90 | 51 | 51 | 1870 | 948 | 98 | 35 [31, 41] | 69 |
| 0.80 | 70 | 69 | 2444 | 1191 | 140 | 54 [50, 61] | 107 |
| 0.70 | 74 | 73 | 2680 | 1314 | 159 | 58 [54, 62] | 126 |

For comparison, Earnings-21 test had 11 calls, 254 evaluated turns, 21 domain turns. Every row of the grid gives a larger call-disjoint test set than Earnings-21.

Limit that the data cannot settle: at lower coverage, a turn's start and end are inferred from the nearest timed tokens, so the audio-to-text match at the boundaries is Not verifiable without listening or forced re-alignment. The 0.95 row has the fewest boundary assumptions and the smallest test set (median 17 calls, still larger than 11).

## 4. Draft amendments (to be appended to PLAN.md section 13 if approved)

A1. Data. Use Earnings-22 only, at the pinned revision above. A call is usable if timestamp coverage is at least **0.95** (proposed; the owner may pick another row of the grid, but the choice is made before any audio is decoded and is not revisited). This gives 34 usable calls, 34 tickers.

A2. Partitions. Group by ticker so no company is in two partitions. Shuffle usable tickers with a new fixed seed (proposed 20261211), fill the train pool until it holds at least 200 turns of 30 s or less, take 4 calls as dev, and the remainder is test. Counts are written to a splits file and recorded in RESULTS.md before any model is trained. The test partition is sealed until training is finished.

A3. Arms. Only those the two hypotheses need: B(N) at N = 10, 25, 50; F_m(N) at the same N; C2 and D. No A-only, E, E0, C, or F (non-matched) arms. Recipes are those in PLAN section 5 unchanged: LoRA r = 32, alpha = 64, dropout 0.05, lr 5e-5, fp16, effective batch 8; B 100 steps; F_m 200 steps with 50/50 real and synthetic examples, same synthetic corpora construction as the Earnings-21 F. Five seeds (11, 22, 33, 44, 55).

A4. Hypotheses, carried over without change.
- H2-rep: WER(D) minus WER(C2), overall. Supported if the adjusted interval excludes zero on the negative side.
- H4m-rep: WER(F_m(N)) minus WER(B(N)), overall, at N = 10, 25, 50. Supported at N if the adjusted interval excludes zero on the negative side **and** the common-speech upper bound of the 95% paired interval for F_m(N) minus B(N) is at most **M = 1.0 pp**. Supported overall only if supported at every N.
- Win criterion and M are the same as PLAN section 7. They are not re-tuned to the new data.

A5. Statistics. Call-clustered paired bootstrap, 10,000 resamples, with the primary bootstrap seed recorded in PLAN section 7 and its amendments. Family of four tests (H2-rep and H4m-rep at three N); Holm step-down, adjusted level 1 - 0.05/k.

A6. Decoding duplication, fixed before use. The Earnings-21 H2 result was driven by long turns emitted twice under 30 s / 5 s-stride chunked decoding. For the replication, per-clip results are reported both as-is and with a preregistered duplication flag: a hypothesis output is flagged if the hypothesis has more than 1.6 times as many words as the reference. The primary analysis uses all clips unmodified (so the rule is not changed to suit the outcome), and the flagged-clip count per arm and seed is reported beside every contrast, together with the contrast recomputed without flagged clips as a labelled secondary result. The 1.6 threshold is proposed; owner to approve before use. Changing the chunking parameters is not proposed, because that would change the decoding between the original and the replication.

A7. Reading rule. If H2-rep is not supported, H2 is reported as not replicated. If it is supported but the without-flagged-clips contrast is near zero, it is reported as a decoding effect. H4m-rep supported at no N leaves the Earnings-21 headline (null for H4) unchanged. A mixed result is reported as mixed.

A8. Compute. Training: B 15 adapters (3 N by 5 seeds), F_m 15, C2 5, D 5, so 40 adapters, same machine and recipe as before. This count must be re-confirmed in the lock entry. Not run until approved.

## 5. Open items for the owner

1. Choose the coverage row (0.95 proposed).
2. Approve the 1.6 duplication threshold.
3. Confirm audio terms with Rev, or accept that only transcripts, manifests and WER tables are released.
4. Approve the compute (no run has been started).
