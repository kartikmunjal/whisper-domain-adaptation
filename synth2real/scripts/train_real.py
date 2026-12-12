"""Train arm B (real-only LoRA) with the Phase 1 step-based schedule.

Same model, LoRA settings, learning rate, fp16 and feature pipeline as the
repository's run_finetune.py. Differences, both stated in PLAN.md section 5:
the schedule is a fixed number of optimizer steps at effective batch 8, and
there is no validation set, early stopping or best-checkpoint selection.

The N clips are the first N of a seeded permutation of the train-pool clips of
30 s or less, so budgets are nested within a seed.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def select_clips(manifest, n: int, seed: int):
    import numpy as np
    ids = sorted(manifest["id"])
    order = np.random.default_rng(seed).permutation(len(ids))
    chosen = {ids[i] for i in order[:n]}
    sub = manifest[manifest["id"].isin(chosen)]
    return sub.set_index("id").loc[[ids[i] for i in order[:n]]].reset_index()


def main() -> None:
    p = argparse.ArgumentParser()
    DD = os.environ.get("S2R_DATA_DIR", "data/earnings21")  # Earnings-22 replication sets S2R_DATA_DIR
    p.add_argument("--pool", default=str(REPO / "synth2real" / DD / "train_pool_short_manifest.parquet"))
    p.add_argument("--audio-root", default=str(REPO / "synth2real" / DD))
    p.add_argument("--config", default=str(REPO / "configs/financial_finetune.yaml"))
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--synthetic-manifest", default=None, help="arm F: mix these synthetic clips with the N real clips")
    p.add_argument("--synthetic-share", type=float, default=0.5)
    a = p.parse_args()

    import pandas as pd, yaml, librosa
    from datasets import Dataset
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperProcessor
    from whisper_adapt.data.feature_extraction import DataCollatorSpeechSeq2SeqWithPadding, WhisperFeatureExtractor
    from whisper_adapt.models.whisper_lora import LoRAConfig, build_whisper_lora
    from whisper_adapt.reproducibility import check_base_revision, collect_provenance, seed_everything

    out = Path(a.output_dir)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"Refusing non-empty output directory: {out}")
    seed_everything(a.seed)
    cfg = yaml.safe_load(open(a.config))
    lp, mid, rev = cfg["lora"], cfg["model"]["base_model"], cfg["model"].get("revision")
    model = build_whisper_lora(model_id=mid, lora_cfg=LoRAConfig(
        r=lp["r"], lora_alpha=lp["lora_alpha"], lora_dropout=lp["lora_dropout"], target_modules=lp["target_modules"]), revision=rev)
    base_info = check_base_revision(model, rev)
    processor = WhisperProcessor.from_pretrained(mid, revision=rev)
    processor.tokenizer.set_prefix_tokens(language="en", task="transcribe")
    extractor = WhisperFeatureExtractor(model_id=mid, revision=rev, language="en", task="transcribe")

    sub = select_clips(pd.read_parquet(a.pool), a.n, a.seed)
    records = []
    for _, row in sub.iterrows():
        audio, _ = librosa.load(Path(a.audio_root) / str(row["path"]).replace("\\", "/"), sr=16_000, mono=True)
        r = extractor(audio, row["sentence"])
        records.append({k: r[k].numpy().tolist() for k in ("input_features", "attention_mask", "labels")})
    n_real = len(records)
    if a.synthetic_manifest:
        import numpy as np
        syn = pd.read_parquet(a.synthetic_manifest)
        for _, row in syn.iterrows():
            audio, _ = librosa.load(REPO / str(row["path"]).replace("\\", "/"), sr=16_000, mono=True)
            r = extractor(audio, row["sentence"])
            records.append({k: r[k].numpy().tolist() for k in ("input_features", "attention_mask", "labels")})
    ds = Dataset.from_list(records)
    if a.synthetic_manifest:
        total = a.steps * 8
        k_real = round(total * (1 - a.synthetic_share)); k_syn = total - k_real
        rng = np.random.default_rng(a.seed)
        def cycle(idx, k):
            order = np.concatenate([rng.permutation(idx) for _ in range(-(-k // len(idx)))])
            return order[:k]
        picks = np.concatenate([cycle(np.arange(n_real), k_real), cycle(np.arange(n_real, len(records)), k_syn)])
        ds = ds.select([int(i) for i in picks])  # one epoch over exactly `steps` batches of 8

    model.enable_input_require_grads()
    args = Seq2SeqTrainingArguments(
        output_dir=str(out), max_steps=a.steps,
        per_device_train_batch_size=2, gradient_accumulation_steps=4,  # effective batch 8
        learning_rate=float(cfg["training"]["learning_rate"]), warmup_steps=5,
        fp16=True, gradient_checkpointing=False, logging_steps=10,
        eval_strategy="no", save_strategy="no", report_to=["none"],
        seed=a.seed, data_seed=a.seed, dataloader_num_workers=0, remove_unused_columns=False)
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=ds,
                             data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor=processor),
                             tokenizer=processor.feature_extractor)
    trainer.train()
    model.save_pretrained(str(out / "adapter"))
    prov = collect_provenance(repo_root=REPO, arguments=vars(a), input_files=[a.config, a.pool], seed=a.seed,
                             base_model={"id": mid, **base_info})
    prov["clip_ids"] = list(sub["id"])
    if a.synthetic_manifest:
        prov["synthetic_manifest"] = a.synthetic_manifest; prov["share_synthetic"] = a.synthetic_share
    (out / "run_provenance.json").write_text(json.dumps(prov, indent=2, default=str))
    print("TRAIN_DONE", out)


if __name__ == "__main__":
    main()
