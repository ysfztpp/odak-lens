# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Yusuf Öztop. Part of Odak, https://huggingface.co/ysfztp/odak-bilge-lenses
"""How close does each lens get to the model's own final prediction?

KL divergence and top-1 agreement at every layer, and the layer from which the top guess no longer changes, on held-out
OPUS-100 text and on Wikipedia, in Turkish and English.

    python evaluate_lens.py --lens ysfztp/odak-bilge-lenses --out results.json
    python evaluate_lens.py --lens runs/mix --variants mix --out results.json
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import torch

from lens_loader import TunedLens, normalize, unembed
from train_lens import opus_pairs, pack


def mid(N):
    """The middle layers, 12-29 of 36."""
    return range(round(N / 3), round(5 * N / 6))


def wiki_texts(lang, n=400, seed=0):
    """Paragraph text from the first row group of the wikimedia/wikipedia 20231101.<lang> dump (out-of-domain)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, list_repo_files
    files = sorted(f for f in list_repo_files("wikimedia/wikipedia", repo_type="dataset")
                   if f.startswith(f"20231101.{lang}/") and f.endswith(".parquet"))
    fs = HfFileSystem()
    with fs.open(f"datasets/wikimedia/wikipedia/{files[0]}", "rb") as fh:
        rows = pq.ParquetFile(fh).read_row_group(0, columns=["text"]).column("text").to_pylist()
    rows = [r for r in rows if len(r) > 1500]
    random.Random(seed).shuffle(rows)
    out = []
    for r in rows[:n]:
        paras = [p.strip() for p in r.split("\n") if len(p.strip()) > 200]
        if paras:
            out.append(" ".join(paras[:3])[:1200])
    return out


def eval_sets(tok, seq=128, blocks=32):
    held = opus_pairs()[:2000]                            # kept out of training, see train_lens.py
    S = {}
    for lg, i in (("en", 0), ("tr", 1)):
        S[f"opus_{lg}"] = pack(tok, [p[i] for p in held], seq, blocks * seq)
        S[f"wiki_{lg}"] = pack(tok, wiki_texts(lg), seq, blocks * seq)
    return S


def logprobs(model, lens, l, h):
    """Log-probabilities for hidden states of layer l; lens None = logit lens."""
    return torch.log_softmax(unembed(model, normalize(model, h if lens is None else lens.transform(h, l))), -1)


@torch.no_grad()
def evaluate(model, lenses, S, N, bs=4, chunk=128, say=print):
    """KL, top-1 agreement and exit depth per dataset, lens and layer (hs index 0..N-1)."""
    dev, names = model.device, ["logit", *lenses]
    kl = {d: {n: [0.0] * N for n in names} for d in S}
    top1 = {d: {n: [0.0] * N for n in names} for d in S}
    exit_ = {d: {n: 0.0 for n in names} for d in S}
    for d, X in S.items():
        ntok = 0
        for i in range(0, X.shape[0], bs):
            o = model(input_ids=X[i:i + bs].to(dev), output_hidden_states=True)
            hs = o.hidden_states
            lo = o.logits.reshape(-1, o.logits.shape[-1])
            T = lo.shape[0]
            fin = lo.argmax(-1)
            for n in names:
                match = torch.zeros(N, T, dtype=torch.bool, device=dev)
                for l in range(N):
                    H = hs[l].reshape(-1, hs[l].shape[-1])
                    for c in range(0, T, chunk):
                        lp = torch.log_softmax(lo[c:c + chunk].float(), -1)
                        lq = logprobs(model, lenses.get(n), l, H[c:c + chunk])
                        kl[d][n][l] += float(torch.sum(lp.exp() * (lp - lq)))
                        match[l, c:c + chunk] = lq.argmax(-1) == fin[c:c + chunk]
                        del lq, lp
                    top1[d][n][l] += float(match[l].sum())
                # exit depth: first layer from which the lens top-1 stays equal to the final top-1
                stay = torch.flip(torch.cumprod(torch.flip(match, [0]).int(), 0), [0]).bool()
                first = torch.where(stay.any(0), stay.int().argmax(0), torch.full_like(fin, N))
                exit_[d][n] += float(first.float().sum())
            ntok += T
        for n in names:
            kl[d][n] = [round(v / ntok, 4) for v in kl[d][n]]
            top1[d][n] = [round(v / ntok, 4) for v in top1[d][n]]
            exit_[d][n] = round(exit_[d][n] / ntok, 2)
        say(f"eval {d}: {ntok} tokens; mid-layer KL " +
            "  ".join(f"{n} {sum(kl[d][n][l] for l in mid(N)) / len(mid(N)):.3f}" for n in names))
    return kl, top1, exit_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BILGEM-AI/Bilge-9B-base")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--lens", default="ysfztp/odak-bilge-lenses", help="Hugging Face repo or local folder")
    ap.add_argument("--variants", default="mix,tr,en")
    ap.add_argument("--blocks", type=int, default=32, help="blocks of 128 tokens per dataset")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=torch.float16, device_map={"": 0},
                                                 quantization_config=BitsAndBytesConfig(load_in_8bit=True)).eval()
    S, res = eval_sets(tok, blocks=a.blocks), {}
    for v in ["logit", *a.variants.split(",")]:           # one lens on the GPU at a time (2.4 GB each)
        lens = {} if v == "logit" else {v: TunedLens.from_pretrained(a.lens, variant=v, device=model.device)}
        kl, top1, depth = evaluate(model, lens, S, model.config.num_hidden_layers)
        for name, part in (("kl", kl), ("top1", top1), ("exit_depth", depth)):
            for d in part:
                res.setdefault(name, {}).setdefault(d, {})[v] = part[d][v]
        del lens
        torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
