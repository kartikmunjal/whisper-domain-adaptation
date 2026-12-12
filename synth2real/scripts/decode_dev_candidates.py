"""v2 dev-only decoder comparison (PLAN.md section 13, 2026-12-10, item 2).

Decodes the DEV manifest only, with three decoders, for arms A, B(100), C2, D
(seeds 11..55 where the arm has seeds). Writes one predictions file per
(decoder, system, seed) and never touches the test manifest.

  v1   30 s chunks, 5 s stride (the pipeline used for every v1 result)
  seq  sequential long-form generate() on the whole turn, timestamps on
  sil  silence-based segmentation: cut each turn at the lowest-energy 20 ms
       frame in the last 6 s of each 30 s window, decode segments
       independently, concatenate
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
SR = 16000
CK = ROOT / "checkpoints/synth2real"
DEV = ROOT / "synth2real/data/earnings21/dev_manifest.parquet"
AUDIO = ROOT / "synth2real/data/earnings21"
OUT = ROOT / "synth2real/results/v2_decoder_dev"
SEEDS = [11, 22, 33, 44, 55]
SYSTEMS = {"A": None, "B100": "armB/n100_seed{s}", "C2": "C2/seed_{s}", "D": "D/seed_{s}"}


def segments_sil(x, win=30 * SR, tail=6 * SR, frame=SR // 50):
    cuts, start = [], 0
    while len(x) - start > win:
        lo, hi = start + win - tail, start + win
        seg = x[lo:hi][: (tail // frame) * frame].reshape(-1, frame)
        e = (seg.astype(np.float64) ** 2).mean(axis=1)
        cut = lo + int(np.argmin(e)) * frame + frame // 2
        cuts.append((start, cut)); start = cut
    cuts.append((start, len(x)))
    return [x[a:b] for a, b in cuts if b > a]


def _pinned():
    import yaml
    return yaml.safe_load(open(ROOT / "configs/financial_finetune.yaml"))["model"].get("revision")


PINNED_REVISION = _pinned()


def load_model(adapter):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    import yaml
    from whisper_adapt.reproducibility import check_base_revision
    rev = PINNED_REVISION
    proc = WhisperProcessor.from_pretrained("openai/whisper-small", revision=rev)
    m = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small", revision=rev)
    check_base_revision(m, rev)
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, str(adapter)).merge_and_unload()
    return m.half().cuda().eval(), proc


def gen_short(m, proc, arrays, bs=8):
    import torch
    out = []
    for i in range(0, len(arrays), bs):
        f = proc.feature_extractor(arrays[i:i + bs], sampling_rate=SR, return_tensors="pt").input_features
        with torch.no_grad():
            ids = m.generate(f.half().cuda(), language="en", task="transcribe")
        out += proc.batch_decode(ids, skip_special_tokens=True)
    return out


def decode(decoder, m, proc, clips):
    import torch
    if decoder == "v1":
        from transformers import pipeline
        rec = pipeline("automatic-speech-recognition", model=m, tokenizer=proc.tokenizer,
                       feature_extractor=proc.feature_extractor, torch_dtype=torch.float16, device=0,
                       chunk_length_s=30, stride_length_s=5)
        res = rec([{"raw": c, "sampling_rate": SR} for c in clips], batch_size=4,
                  generate_kwargs={"language": "en", "task": "transcribe"})
        return [r["text"] for r in res]
    if decoder == "seq":
        out = []
        for c in clips:
            if len(c) <= 30 * SR:
                out.append(gen_short(m, proc, [c])[0]); continue
            inp = proc.feature_extractor(c, sampling_rate=SR, return_tensors="pt", truncation=False,
                                         padding="longest", return_attention_mask=True)
            with torch.no_grad():
                ids = m.generate(inp.input_features.half().cuda(), attention_mask=inp.attention_mask.cuda(),
                                 return_timestamps=True, language="en", task="transcribe")
            seq = ids["sequences"] if isinstance(ids, dict) else ids
            out.append(proc.batch_decode(seq, skip_special_tokens=True)[0])
        return out
    if decoder == "sil":
        out = []
        for c in clips:
            segs = segments_sil(c)
            out.append(" ".join(t.strip() for t in gen_short(m, proc, segs)))
        return out
    if decoder == "silfb":
        out = []
        for c in clips:
            segs = segments_sil(c)
            out.append(" ".join(t.strip() for t in gen_short_fallback(m, proc, segs)))
        return out
    raise ValueError(decoder)


FB_STATS = {"segments": 0, "triggered": 0, "exhausted": 0}
FB_SEED, FB_RATIO, FB_TEMPS = 20261212, 2.4, (0.2, 0.4, 0.6, 0.8, 1.0)


def compression_ratio(text):
    import zlib
    b = text.encode("utf-8")
    return len(b) / max(len(zlib.compress(b)), 1)


def gen_short_fallback(m, proc, arrays, bs=8):
    """EXPLORATORY (PLAN.md section 13, 2026-12-12): locked greedy decode, then Whisper's compression-ratio fallback per segment."""
    import torch
    texts = gen_short(m, proc, arrays, bs)
    for i, txt in enumerate(texts):
        FB_STATS["segments"] += 1
        if compression_ratio(txt) <= FB_RATIO:
            continue
        FB_STATS["triggered"] += 1
        f = proc.feature_extractor([arrays[i]], sampling_rate=SR, return_tensors="pt").input_features.half().cuda()
        for T in FB_TEMPS:
            torch.manual_seed(FB_SEED)
            with torch.no_grad():
                ids = m.generate(f, language="en", task="transcribe", do_sample=True, temperature=T)
            cand = proc.batch_decode(ids, skip_special_tokens=True)[0]
            texts[i] = cand
            if compression_ratio(cand) <= FB_RATIO:
                break
        else:
            FB_STATS["exhausted"] += 1
    return texts


def main():
    import librosa, pandas as pd
    ap = argparse.ArgumentParser(); ap.add_argument("--decoders", default="v1,seq,sil")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--manifest", default="dev"); a = ap.parse_args()
    df = pd.read_parquet(AUDIO / f"{a.manifest}_manifest.parquet" if a.manifest != "dev" else DEV)
    if a.limit: df = df.head(a.limit)
    clips = [librosa.load(str(AUDIO / str(p).replace("\\", "/")), sr=SR, mono=True)[0] for p in df["path"]]
    ids = df["id"].astype(str).tolist()
    out_dir = OUT if a.manifest == "dev" else OUT.parent / f"v2_decoder_{a.manifest}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, pat in SYSTEMS.items():
        for s in ([0] if pat is None else SEEDS):
            adapter = None if pat is None else CK / pat.format(s=s) / "adapter"
            m = proc = None
            for d in a.decoders.split(","):
                f = out_dir / f"{d}__{name}__seed{s}{'__lim' if a.limit else ''}.json"
                if f.exists(): continue
                if m is None: m, proc = load_model(adapter)
                hyp = decode(d, m, proc, clips)
                f.write_text(json.dumps({"decoder": d, "system": name, "seed": s, "adapter": str(adapter),
                                         "predictions": dict(zip(ids, hyp))}, indent=1), encoding="utf-8")
                print("DONE", f.name, flush=True)
            del m


if __name__ == "__main__":
    main()
