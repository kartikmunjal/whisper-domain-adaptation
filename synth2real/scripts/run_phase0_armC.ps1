# Phase 0: regenerate the naive template corpus and retrain arm C (five seeds)
# with the repository's unchanged LoRA configuration. Run from the repo root.
param([string]$Python = "C:\s2r_env311\Scripts\python.exe")
$ErrorActionPreference = "Stop"
# required by the repo's deterministic-algorithms setting (reproducibility.py)
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
function Run { & $Python @args; if ($LASTEXITCODE -ne 0) { throw "failed: $args" } }

if (-not (Test-Path data\financial_research\train_manifest.parquet)) {
  Run scripts\prepare_financial_research_data.py
}
foreach ($seed in 11, 22, 33, 44, 55) {
  $out = "checkpoints\synth2real\armC\seed_$seed"
  if (Test-Path "$out\adapter") { Write-Host "seed $seed already trained"; continue }
  Run scripts\run_finetune.py `
    --config configs\financial_finetune.yaml `
    --train_manifest data\financial_research\train_manifest.parquet `
    --eval_manifest data\financial_research\validation_manifest.parquet `
    --output_dir $out --seed $seed
}
Write-Output ARMC_DONE
