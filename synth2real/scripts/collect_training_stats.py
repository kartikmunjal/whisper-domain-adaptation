"""Exploratory: per-run training diagnostics from existing logs and adapters. No training, no decoding.

For every adapter under checkpoints/synth2real it reports the loss curve summary (from the Trainer log
lines captured in the launcher logs), the learning-rate schedule, gradient norms, and the size of the
learned LoRA update (Frobenius norm of scale * B @ A per module, totalled). Needs torch + safetensors.
Output: a JSON list, one row per run.
"""
import argparse, ast, json, math, re
from pathlib import Path

LOSS = re.compile(r"\{'loss': [^}]*\}")
MARK = re.compile(r"TRAIN_DONE\s+\S*?[\\/]checkpoints[\\/]synth2real[\\/](?P<path>\S+)|^TRAINED (?P<arm>\S+) (?P<a>\d+)(?: (?P<b>\d+))?\s*$", re.M)


def parse_log(path):
    """Return {run_dir_relative_to_ckpt: [logged dicts]}. Loss dicts precede the marker that closes the run."""
    text = Path(path).read_text(errors="ignore").replace("\r", "\n")
    runs, cur = {}, []
    for m in re.finditer(r"\{'loss': [^}]*\}|TRAIN_DONE [^\n]*|^TRAINED [^\n]*", text, re.M):
        tok = m.group(0)
        if tok.startswith("{'loss'"):
            cur.append(eval(tok, {"__builtins__": {}}, {"nan": float("nan"), "inf": float("inf")})); continue  # tokens come from our own Trainer logs; nan/inf appear when training diverges
        if tok.startswith("TRAIN_DONE"):
            key = tok.split("synth2real")[-1].strip("\\/ \r").replace("\\", "/")      # armB/n10_seed11
        else:
            parts = tok.split()[1:]                                                  # C2 11 | F 10 11 | Fm 10 11
            key = f"{parts[0]}/seed_{parts[1]}" if len(parts) == 2 else f"arm{parts[0]}/n{parts[1]}_seed{parts[2]}"
        if cur or key not in runs:
            runs[key] = cur
        cur = []
    return runs


def adapter_stats(adapter_dir):
    import torch
    from safetensors.torch import load_file
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    t = load_file(str(adapter_dir / "adapter_model.safetensors"))
    mods = {}
    for k, v in t.items():
        base = k.split(".lora_")[0]; mods.setdefault(base, {})["A" if ".lora_A." in k else "B"] = v.float()
    tot_sq, b_sq, a_sq, n_nan = 0.0, 0.0, 0.0, 0
    for m in mods.values():
        d = scale * (m["B"] @ m["A"]); tot_sq += float((d ** 2).sum()); b_sq += float((m["B"] ** 2).sum()); a_sq += float((m["A"] ** 2).sum())
        n_nan += int(torch.isnan(d).any())
    return {"delta_fro_total": math.sqrt(tot_sq), "B_fro_total": math.sqrt(b_sq), "A_fro_total": math.sqrt(a_sq),
            "n_modules": len(mods), "n_nan_modules": n_nan, "lora_scale": scale}


def summarise(rows):
    tr = [r for r in rows if "eval_loss" not in r and "train_runtime" not in r]
    if not tr:
        return {}
    L = [r["loss"] for r in tr]; nonfinite = [(i, k) for i, r in enumerate(tr) for k, v in r.items() if isinstance(v, float) and not math.isfinite(v)]; n_nonfinite = len(nonfinite); G = [r.get("grad_norm") for r in tr if r.get("grad_norm") is not None]; LR = [r["learning_rate"] for r in tr if "learning_rate" in r]
    return {"n_nonfinite_logged_values": n_nonfinite, "nonfinite_at": nonfinite, "n_logged": len(L), "loss_first": L[0], "loss_last3_mean": sum(L[-3:]) / len(L[-3:]), "loss_min": min(x for x in L if math.isfinite(x)) if any(math.isfinite(x) for x in L) else None,
            "grad_norm_max": max(x for x in G if math.isfinite(x)) if any(math.isfinite(x) for x in G) else None, "grad_norm_last": G[-1] if G else None,
            "lr_first": LR[0] if LR else None, "lr_last": LR[-1] if LR else None, "lr_max": max(LR) if LR else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--log", action="append", default=[], help="path to a launcher log (repeatable)")
    ap.add_argument("--out", required=True); a = ap.parse_args()
    logs = {}
    for path in a.log:
        for k, v in parse_log(path).items():
            if v or k not in logs:
                logs[k] = v
    out = []
    ck = Path(a.ckpt)
    for ad in sorted(ck.glob("*/*/adapter")) + sorted(ck.glob("*/*/*/adapter")):
        run = ad.parent; rel = run.relative_to(ck).as_posix(); arm = rel.split("/")[0]
        m = re.search(r"seed_?(\d+)", rel); seed = int(m.group(1))
        n = re.search(r"n(\d+)_seed", rel); n = int(n.group(1)) if n else None
        row = {"run": rel, "arm": arm, "n": n, "seed": seed, **adapter_stats(ad)}
        if logs.get(rel):
            row.update(summarise(logs[rel]))
        out.append(row)
    Path(a.out).write_text(json.dumps(out, indent=1)); print(len(out), "runs;", sum(1 for r in out if "loss_first" in r), "with logs")


if __name__ == "__main__":
    main()
