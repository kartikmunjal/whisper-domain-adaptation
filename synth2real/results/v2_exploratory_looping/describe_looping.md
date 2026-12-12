# Exploratory: description of decoding loops from existing sil decodes (2026-12-12)

EXPLORATORY, not preregistered beyond the plan note. Flag: hypothesis words above 1.6 times reference words. No decoding or training was done for this.

## Earnings-21 test (254 clips, 76 decodes)

### a(i) flagged-decode rate by arm and N (flagged decodes / all decodes of that arm)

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

### a(ii) by clip duration (flagged decodes / decodes, by system group)

| group | clips | A | B10 | B25 | B50 | B100 | all other arms |
|---|---:|---|---|---|---|---|---|
| under 5 s | 0 | | | | | | |
| 5 to 30 s | 123 | 0.0% (0/123) | 0.3% (2/615) | 0.0% (0/615) | 0.0% (0/615) | 0.0% (0/615) | 0.0% (1/6765) |
| over 30 s | 131 | 0.0% (0/131) | 0.0% (0/655) | 0.0% (0/655) | 0.2% (1/655) | 0.5% (3/655) | 0.1% (8/7205) |

### a(iii) by reference type (flagged decodes / decodes, by system group)

| group | clips | A | B10 | B25 | B50 | B100 | all other arms |
|---|---:|---|---|---|---|---|---|
| short disfluent (<=15 words) | 1 | 0.0% (0/1) | 0.0% (0/5) | 0.0% (0/5) | 0.0% (0/5) | 0.0% (0/5) | 0.0% (0/55) |
| short fluent (<=15 words) | 3 | 0.0% (0/3) | 0.0% (0/15) | 0.0% (0/15) | 0.0% (0/15) | 0.0% (0/15) | 0.0% (0/165) |
| longer (>15 words) | 250 | 0.0% (0/250) | 0.2% (2/1250) | 0.0% (0/1250) | 0.1% (1/1250) | 0.2% (3/1250) | 0.1% (9/13750) |

### a(iv) clip duration (s): train-pool short clips against test clips

| set | n | mean | p10 | p25 | median | p75 | p90 | max | share over 30 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train_pool_short | 216 | 16.8 | 6.2 | 8.7 | 16.9 | 23.9 | 28.3 | 30.0 | 0.0% |
| test | 254 | 51.4 | 7.7 | 16.8 | 31.4 | 73.7 | 112.4 | 296.1 | 51.6% |

## Earnings-22 test (418 clips, 21 decodes)

### a(i) flagged-decode rate by arm and N (flagged decodes / all decodes of that arm)

| system | decodes | flagged decodes | rate | distinct clips ever flagged |
|---|---:|---:|---:|---:|
| A | 418 | 0 | 0.00% | 0 |
| B10 | 2090 | 25 | 1.20% | 10 |
| B25 | 2090 | 39 | 1.87% | 21 |
| B50 | 2090 | 37 | 1.77% | 19 |
| B100 | 2090 | 43 | 2.06% | 20 |

### a(ii) by clip duration (flagged decodes / decodes, by system group)

| group | clips | A | B10 | B25 | B50 | B100 | all other arms |
|---|---:|---|---|---|---|---|---|
| under 5 s | 0 | | | | | | |
| 5 to 30 s | 191 | 0.0% (0/191) | 1.2% (11/955) | 0.9% (9/955) | 1.0% (10/955) | 0.7% (7/955) | n/a |
| over 30 s | 227 | 0.0% (0/227) | 1.2% (14/1135) | 2.6% (30/1135) | 2.4% (27/1135) | 3.2% (36/1135) | n/a |

### a(iii) by reference type (flagged decodes / decodes, by system group)

| group | clips | A | B10 | B25 | B50 | B100 | all other arms |
|---|---:|---|---|---|---|---|---|
| short disfluent (<=15 words) | 7 | 0.0% (0/7) | 28.6% (10/35) | 20.0% (7/35) | 17.1% (6/35) | 5.7% (2/35) | n/a |
| short fluent (<=15 words) | 8 | 0.0% (0/8) | 0.0% (0/40) | 0.0% (0/40) | 0.0% (0/40) | 0.0% (0/40) | n/a |
| longer (>15 words) | 403 | 0.0% (0/403) | 0.7% (15/2015) | 1.6% (32/2015) | 1.5% (31/2015) | 2.0% (41/2015) | n/a |

### a(iv) clip duration (s): train-pool short clips against test clips

| set | n | mean | p10 | p25 | median | p75 | p90 | max | share over 30 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train_pool_short | 201 | 14.9 | 6.4 | 8.4 | 14.8 | 20.4 | 24.7 | 29.8 | 0.0% |
| test | 418 | 52.8 | 7.5 | 17.2 | 34.1 | 67.9 | 119.7 | 271.9 | 54.3% |
