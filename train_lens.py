# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Yusuf Öztop. Part of Odak, https://huggingface.co/ysfztp/odak-bilge-lenses
"""Train tuned lenses (Belrose et al. 2023) for Bilge-9B-base on a single 16 GB GPU.

One affine translator per layer, h -> h + A h + b, starting at zero (= the logit lens) and trained to minimise
KL(final-layer distribution || lens distribution). Text: the two sides of OPUS-100 en-tr, so the content is the same
in both languages; `mix` alternates Turkish and English blocks.

How it fits on a T4: the model is loaded in 8-bit, and with --offload the Adam states live in CPU memory and each layer
is updated right after its own backward pass, so only one layer's gradient is on the GPU at a time.

Layer numbers follow `output_hidden_states`: lens k reads hidden_states[k], 0 is the input embedding.

    python train_lens.py --lang mix --tokens 400000 --offload --out runs/mix
    python train_lens.py --random --lang mix --offload --max-steps 3 --out /tmp/check      # CPU, no download

The best held-out snapshot goes to OUT/lenses/<lang>/, in the format that lens_loader.py reads.
"""
from __future__ import annotations
import argparse, gc, json, math, os, random, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

from lens_loader import LensConfig, TunedLens

MODEL_ID = "BILGEM-AI/Bilge-9B-base"


# ----------------------------------------------------------------------------------------------- data

def opus_pairs(n_max=200_000, seed=0):
    """(en, tr) sentence pairs from OPUS-100 en-tr (train split)."""
    from huggingface_hub import list_repo_files, hf_hub_download
    import pyarrow.parquet as pq
    files = [f for f in list_repo_files("Helsinki-NLP/opus-100", repo_type="dataset")
             if f.startswith("en-tr/") and "train" in f and f.endswith(".parquet")]
    rows = []
    for f in sorted(files):
        for r in pq.read_table(hf_hub_download("Helsinki-NLP/opus-100", f, repo_type="dataset")).to_pylist():
            tr = r["translation"]
            if len(tr["en"]) > 20 and len(tr["tr"]) > 20:
                rows.append((tr["en"], tr["tr"]))
        if len(rows) >= n_max:
            break
    random.Random(seed).shuffle(rows)
    return rows[:n_max]


def pack(tok, sents, seq, n_tokens):
    """Concatenate sentences (newline-separated) into [N, seq] token blocks until n_tokens."""
    ids, blocks = [], []
    for s in sents:
        ids += tok.encode(s + "\n", add_special_tokens=False)
        while len(ids) >= seq:
            blocks.append(ids[:seq])
            ids = ids[seq:]
            if len(blocks) * seq >= n_tokens:
                return torch.tensor(blocks)
    return torch.tensor(blocks)


def interleave(a, b):
    """Alternate the rows of two block tensors (mix lens: every other block Turkish)."""
    n = min(len(a), len(b))
    out = torch.empty((2 * n, a.shape[1]), dtype=a.dtype)
    out[0::2], out[1::2] = a[:n], b[:n]
    return out


# ----------------------------------------------------------------------------------------------- model

def load(args):
    if args.random:                                           # tiny random Qwen3 for a CPU sanity check
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(0)
        cfg = Qwen3Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512)
        model = Qwen3ForCausalLM(cfg).eval()
        return model, None, torch.device("cpu"), "random-tiny-qwen3"
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    kw = dict(dtype=torch.float16, device_map={"": 0}, revision=args.revision)
    if args.quant == "int8":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif args.quant == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok, dev, args.model.split("/")[-1]


def backbone(model):
    m = model.model
    assert hasattr(m, "layers") and hasattr(m, "norm")
    return m


# ----------------------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--quant", choices=["int8", "nf4", "none"], default="int8")
    ap.add_argument("--lang", choices=["en", "tr", "mix"], required=True)
    ap.add_argument("--layers", default="all", help="all, or a comma list of indices")
    ap.add_argument("--tokens", type=int, default=400_000)
    ap.add_argument("--pool-tokens", type=int, default=1_600_000, help="data packed once; runs (and resumes) read it in a fixed order")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--check", type=int, default=100, help="held-out check every k steps (best kept)")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--offload", action="store_true", help="Adam states on CPU, per-layer updates")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after k steps (pilot)")
    ap.add_argument("--time-limit", type=float, default=0, help="minutes; stop cleanly and save before")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def say(*x):
        s = " ".join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    model, tok, dev, name = load(a)
    bb = backbone(model)
    N = len(bb.layers)
    W = model.get_output_embeddings().weight                 # [V, d], fp16 (bnb keeps lm_head unquantized)
    d = W.shape[1]
    if a.layers == "all":
        layers = list(range(N))                                # hidden_states[0..N-1]; the last one needs no lens
    else:
        layers = [int(x) for x in a.layers.split(",")]
    say(f"== {time.strftime('%Y-%m-%d %H:%M:%S')} model={name} quant={a.quant} lang={a.lang} layers={layers} "
        f"offload={a.offload} device={dev}")
    if dev.type == "cuda":
        say(f"GPU memory after load: {torch.cuda.memory_allocated() / 1e9:.1f} GB")

    # ------------------------------------------------------------------ data
    if a.random:
        g = torch.Generator().manual_seed(0)
        X = torch.randint(0, W.shape[0], (max(4, a.tokens // a.seq), a.seq), generator=g)
        H = {lg: torch.randint(0, W.shape[0], (4, a.seq), generator=g) for lg in ("en", "tr")}
    else:
        pairs = opus_pairs()
        held, train = pairs[:2000], pairs[2000:]
        pool = max(a.pool_tokens, a.tokens)
        if a.lang == "mix":
            X = interleave(pack(tok, [p[1] for p in train], a.seq, pool // 2),
                           pack(tok, [p[0] for p in train], a.seq, pool // 2))
        else:
            X = pack(tok, [p[0] if a.lang == "en" else p[1] for p in train], a.seq, pool)
        H = {lg: pack(tok, [p[0] if lg == "en" else p[1] for p in held], a.seq, 16 * a.seq) for lg in ("en", "tr")}
    say(f"data pool {tuple(X.shape)} = {X.numel()} tokens; this run uses {min(X.shape[0], a.tokens // a.seq)} blocks; held-out blocks EN {tuple(H['en'].shape)} TR {tuple(H['tr'].shape)}")

    # ------------------------------------------------------------------ parameters and optimiser
    P = {l: dict(A=torch.zeros(d, d, device=dev, requires_grad=True),
                 b=torch.zeros(d, device=dev, requires_grad=True)) for l in layers}
    start = 0
    best = [float("inf"), None, -1]                           # score, path of the best snapshot on disk, step
    if a.resume and (out / "ckpt.pt").exists():
        ck = torch.load(out / "ckpt.pt", map_location="cpu", weights_only=True)
        for l in layers:
            P[l]["A"].data.copy_(ck["P"][l]["A"].to(dev))
            P[l]["b"].data.copy_(ck["P"][l]["b"].to(dev))
        start = ck["step"]
        if ck.get("best_step", -1) > 0 and (out / "best.pt").exists():
            best = [ck["best"], out / "best.pt", ck["best_step"]]
        del ck
        gc.collect()
        say(f"resumed from step {start} (optimiser state restarts; best so far at step {best[2]})")
    b1, b2, eps = 0.9, 0.999, 1e-8
    pin = dev.type == "cuda"
    S = {l: {k: dict(m=torch.zeros_like(v, device="cpu" if a.offload else dev),
                     v=torch.zeros_like(v, device="cpu" if a.offload else dev)) for k, v in P[l].items()}
         for l in layers}
    if a.offload and pin:
        for l in layers:
            for k in S[l]:
                S[l][k]["m"] = S[l][k]["m"].pin_memory()
                S[l][k]["v"] = S[l][k]["v"].pin_memory()
    steps = max(1, min(X.shape[0], a.tokens // a.seq) // a.bs)
    total_steps = steps
    if a.max_steps:
        steps = min(steps, start + a.max_steps)

    def lr_at(s):                                              # warm-up, then linear decay
        total = total_steps
        return a.lr * min(1.0, (s + 1) / 20) * max(0.05, 1 - s / total)

    @torch.no_grad()
    def adam(l, s, scale):
        lr = lr_at(s)
        for k, p in P[l].items():
            g = p.grad.mul_(scale)
            st = S[l][k]
            m = st["m"].to(dev, non_blocking=True)
            v = st["v"].to(dev, non_blocking=True)
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            t = s + 1
            denom = (v / (1 - b2 ** t)).sqrt_().add_(eps)
            p.addcdiv_(m, denom, value=-lr / (1 - b1 ** t))
            if a.offload:
                st["m"].copy_(m, non_blocking=True)
                st["v"].copy_(v, non_blocking=True)
            p.grad = None

    # ------------------------------------------------------------------ forward pieces
    def capture(ids):
        """hidden_states[l] for the fitted layers, flattened to [B*T, d], and the final logits [B*T, V]."""
        with torch.no_grad():
            o = model(input_ids=ids.to(dev), output_hidden_states=True)
        hs = o.hidden_states
        return {l: hs[l].reshape(-1, d) for l in layers}, o.logits.reshape(-1, o.logits.shape[-1])

    def lens_logq(l, h):
        z = h.float() + h.float() @ P[l]["A"].T + P[l]["b"]
        z = bb.norm(z)
        return torch.log_softmax(F.linear(z.to(W.dtype), W).float(), -1)

    @torch.no_grad()
    def heldout_kl(lg, use_lens=True):
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        tot = {l: 0.0 for l in layers}
        n = 0
        for i in range(0, H[lg].shape[0], a.bs):
            st, lo = capture(H[lg][i:i + a.bs])
            for c in range(0, lo.shape[0], a.chunk):
                lp = torch.log_softmax(lo[c:c + a.chunk].float(), -1)
                for l in layers:
                    h = st[l][c:c + a.chunk]
                    lq = lens_logq(l, h) if use_lens else torch.log_softmax(
                        F.linear(bb.norm(h).to(W.dtype), W).float(), -1)
                    tot[l] += float(torch.sum(lp.exp() * (lp - lq)))
                    del lq
            n += lo.shape[0]
        return {l: tot[l] / n for l in layers}

    def snapshot():                                            # fp16 A on CPU: 1.2 GB for 36 layers (RAM is tight)
        return {l: dict(A=P[l]["A"].detach().half().cpu(), b=P[l]["b"].detach().float().cpu()) for l in layers}

    def save_ckpt(s):
        snap = snapshot()
        torch.save({"step": s, "P": snap, "best": best[0], "best_step": best[2]}, out / "ckpt.tmp")
        del snap
        gc.collect()
        os.replace(out / "ckpt.tmp", out / "ckpt.pt")

    # ------------------------------------------------------------------ baseline
    base = {lg: heldout_kl(lg, use_lens=False) for lg in ("en", "tr")}
    say("held-out KL of the logit lens (nats):")
    for l in layers:
        say(f"  hs[{l:2d}]  EN {base['en'][l]:7.3f}  TR {base['tr'][l]:7.3f}")
    fit_lang = "tr" if a.lang == "tr" else "en" if a.lang == "en" else None

    def score(hk):                                            # model selection: fitting language, or both for mix
        if fit_lang:
            return sum(hk[fit_lang].values()) / len(layers)
        return sum(sum(hk[lg].values()) for lg in ("en", "tr")) / (2 * len(layers))

    order = torch.randperm(X.shape[0], generator=torch.Generator().manual_seed(0))
    t_train = time.time()
    s = start
    for s in range(start, steps):
        ids = X[order[s * a.bs:(s + 1) * a.bs]]
        st, lo = capture(ids)
        tot = 0.0
        frac = [(min(c + a.chunk, lo.shape[0]) - c) / lo.shape[0] for c in range(0, lo.shape[0], a.chunk)]
        for l in layers:                                       # layer outer: one vocab-sized graph at a time
            for j, c in enumerate(range(0, lo.shape[0], a.chunk)):
                lp = torch.log_softmax(lo[c:c + a.chunk].float(), -1)
                lq = lens_logq(l, st[l][c:c + a.chunk])
                loss = (lp.exp() * (lp - lq)).sum(-1).mean() * frac[j]
                loss.backward()
                tot += float(loss.detach()) / len(layers)
            if a.offload:                                      # per-layer clip (total norm <= clip) and update
                gn = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in P[l].values()))
                lim = a.clip / math.sqrt(len(layers))
                adam(l, s, min(1.0, lim / (float(gn) + 1e-6)))
        if not a.offload:                                      # global clip
            gs = [p.grad for v in P.values() for p in v.values()]
            gn = torch.sqrt(sum((g.float() ** 2).sum() for g in gs))
            scale = min(1.0, a.clip / (float(gn) + 1e-6))
            for l in layers:
                adam(l, s, scale)
        el = time.time() - t_train
        per = el / (s + 1 - start)
        if s % 10 == 0 or s == steps - 1:
            eta = per * (steps - s - 1) / 60
            mem = f" mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB" if dev.type == "cuda" else ""
            say(f"step {s + 1}/{steps} KL {tot:.4f}  {per:.1f}s/step  eta {eta:.0f} min{mem}")
        if (s + 1) % a.save_every == 0:
            save_ckpt(s + 1)
        if (s + 1) % a.check == 0 or s == steps - 1:
            hk = {lg: heldout_kl(lg) for lg in ("en", "tr")}
            m = score(hk)
            say(f"   held-out KL mean over layers: EN {sum(hk['en'].values()) / len(layers):.4f}  "
                f"TR {sum(hk['tr'].values()) / len(layers):.4f}  (selection score {m:.4f})")
            if m < best[0]:                                    # keep the best on disk, not in RAM
                snap = snapshot()
                torch.save(snap, out / "best.tmp")
                os.replace(out / "best.tmp", out / "best.pt")
                del snap
                gc.collect()
                best = [m, out / "best.pt", s + 1]
        if a.time_limit and (time.time() - t0) / 60 > a.time_limit:
            say(f"time limit reached at step {s + 1}; saving and stopping")
            save_ckpt(s + 1)
            break

    if best[1] is not None:
        bst = torch.load(best[1], map_location="cpu", weights_only=True)
        for l in layers:
            P[l]["A"].data.copy_(bst[l]["A"].float().to(dev))
            P[l]["b"].data.copy_(bst[l]["b"].to(dev))
        del bst
        gc.collect()
    fit = {lg: heldout_kl(lg) for lg in ("en", "tr")}
    say(f"held-out KL after fitting on {a.lang.upper()} (best check at step {best[2]}): logit lens -> tuned lens")
    for l in layers:
        say(f"  hs[{l:2d}]  EN {base['en'][l]:7.3f} -> {fit['en'][l]:7.3f}   TR {base['tr'][l]:7.3f} -> {fit['tr'][l]:7.3f}")

    # ------------------------------------------------------------------ export
    final = snapshot()
    cfg = LensConfig(base_model=a.model, num_layers=N, d_model=d, variant=a.lang, base_model_revision=a.revision)
    lens = TunedLens(cfg)
    for l in layers:
        lens.translators[l].weight.data.copy_(final[l]["A"].float())
        lens.translators[l].bias.data.copy_(final[l]["b"])
    lens.save_pretrained(out, extra=dict(training_tokens=int(steps * a.bs * a.seq), training_steps=best[2]))
    json.dump(dict(variants=[a.lang]), open(out / "config.json", "w"))
    res = dict(model=a.model, revision=a.revision, quant=a.quant, lang=a.lang, layers=layers,
               tokens=int(steps * a.bs * a.seq), steps_done=s + 1, best_step=best[2], seq=a.seq, bs=a.bs, lr=a.lr,
               offload=a.offload, data="Helsinki-NLP/opus-100 en-tr (train; first 2000 shuffled pairs held out)",
               kl_logit=base, kl_tuned=fit, minutes=(time.time() - t0) / 60)
    json.dump(res, open(out / "results.json", "w"), indent=1)
    say(f"saved lens to {out}  total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
