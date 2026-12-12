# Phase 0: score arm C (five adapters) against arm A (frozen) on the Phase 0 set
# (train-pool and dev calls; test calls are not used). Run from the repo root.
param([string]$Python = "C:\s2r_env311\Scripts\python.exe")
$ErrorActionPreference = "Stop"
$adapters = @()
foreach ($seed in 11, 22, 33, 44, 55) { $adapters += @("--adapter", "checkpoints\synth2real\armC\seed_$seed\adapter") }
New-Item -ItemType Directory -Force synth2real\results\phase0 | Out-Null
& $Python -m synth2real.slice_eval `
  --manifest synth2real\data\earnings21\phase0_manifest.parquet `
  --audio-root synth2real\data\earnings21 `
  --config synth2real\configs\metrics_earnings21.yaml `
  --model openai/whisper-small @adapters `
  --reference-model openai/whisper-small `
  --label "C naive synthetic" --reference-label "A frozen" `
  --cache-dir synth2real\.slice_eval_cache --batch-size 4 `
  --out synth2real\results\phase0\armC_vs_armA.json
if ($LASTEXITCODE -ne 0) { throw "evaluation failed" }
Write-Output EVAL_DONE
