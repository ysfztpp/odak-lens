# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Yusuf Öztop. Part of Odak, https://huggingface.co/ysfztp/odak-bilge-lenses
"""Odak: load and use the tuned lenses for Bilge-9B-base.

One file; needs only torch, transformers, safetensors and huggingface_hub.

A tuned lens maps the hidden state after any layer to a next-token distribution:
    logits_l = lm_head(final_norm(h_l + W_l h_l + b_l))
with one affine translator (W_l, b_l) per layer, trained so that this distribution matches the model's final one
(Belrose et al. 2023).

Layer numbers follow `output_hidden_states`: 0 is the input embedding, k is the state after layer k. The lenses cover
0..35; layer 36 is the model's own output, which needs no lens.

    from lens_loader import TunedLens
    lens = TunedLens.from_pretrained("ysfztp/odak-bilge-lenses", variant="mix")      # or "tr", "en"
    for row in lens.trace(model, tokenizer, "Türkiye'nin başkenti Ankara'dır, en kalabalık şehri ise"):
        print(row["layer"], row["top"])
"""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import torch


@dataclass
class LensConfig:
    base_model: str
    num_layers: int
    d_model: int
    variant: str
    base_model_revision: str | None = None
    index_convention: str = "hidden_states"


class TunedLens(torch.nn.Module):
    def __init__(self, cfg: LensConfig):
        super().__init__()
        self.cfg = cfg
        self.translators = torch.nn.ModuleList(
            torch.nn.Linear(cfg.d_model, cfg.d_model) for _ in range(cfg.num_layers))
        for t in self.translators:
            torch.nn.init.zeros_(t.weight)
            torch.nn.init.zeros_(t.bias)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(cls, repo_or_dir: str, variant: str = "mix", revision: str | None = None,
                        dtype=torch.float32, device="cpu") -> "TunedLens":
        """Load one lens ("mix", "tr" or "en") from the Hugging Face repo or from a local copy of it."""
        from safetensors.torch import load_file
        local = Path(repo_or_dir)

        def path(name):
            if local.is_dir():
                return local / name
            from huggingface_hub import hf_hub_download
            return hf_hub_download(repo_or_dir, name, revision=revision)

        root = Path(path("config.json"))
        if root.is_file():
            variants = json.loads(root.read_text(encoding="utf-8"))["variants"]
            if variant not in variants:
                raise ValueError(f"no lens called {variant!r}; choose one of: {', '.join(variants)}")
        raw = json.loads(Path(path(f"lenses/{variant}/config.json")).read_text(encoding="utf-8"))
        cfg = LensConfig(**{k: raw[k] for k in LensConfig.__dataclass_fields__ if k in raw})
        lens = cls(cfg)
        state = load_file(str(path(f"lenses/{variant}/lens.safetensors")))
        lens.translators.load_state_dict({k.removeprefix("translators."): v for k, v in state.items()})
        return lens.to(device=device, dtype=dtype).eval()

    def save_pretrained(self, out_dir: str | Path, extra: dict | None = None):
        from safetensors.torch import save_file
        out = Path(out_dir) / "lenses" / self.cfg.variant
        out.mkdir(parents=True, exist_ok=True)
        save_file({f"translators.{k}": v.detach().half().contiguous() for k, v in self.translators.state_dict().items()},
                  str(out / "lens.safetensors"))
        (out / "config.json").write_text(
            json.dumps({**self.cfg.__dict__, **(extra or {})}, indent=1, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_lens_core(cls, path, base_model, num_layers, d_model, variant, revision=None):
        """Convert fit_lens.py output ({hs index: {A, b}}) to this class."""
        ck = torch.load(path, map_location="cpu", weights_only=True)
        lens = cls(LensConfig(base_model, num_layers, d_model, variant, revision))
        for i, v in ck.items():
            lens.translators[int(i)].weight.data.copy_(v["A"].float())
            lens.translators[int(i)].bias.data.copy_(v["b"].float())
        return lens

    # ------------------------------------------------------------------ use
    def transform(self, h: torch.Tensor, layer: int) -> torch.Tensor:
        """h + W h + b, in the lens's own precision (float32 unless you chose otherwise)."""
        t = self.translators[layer]
        h = h.to(t.weight.device, t.weight.dtype)
        return h + t(h)

    @torch.no_grad()
    def logits(self, model, h: torch.Tensor, layer: int) -> torch.Tensor:
        """Lens logits for hidden state(s) h taken from output_hidden_states[layer]."""
        return unembed(model, normalize(model, self.transform(h, layer)))

    @torch.no_grad()
    def trace(self, model, tok, text: str, topk: int = 3, position: int = -1, layers=None, logit_lens=False):
        """Top-k guesses for the token after `position`, layer by layer.

        Returns a list of {"layer": k, "top": [(token, probability), ...]}. Layers 0..35 are read through this lens
        (or through the plain logit lens with logit_lens=True); layer 36 is the model's own output."""
        enc = tok(text, return_tensors="pt").to(model.device)
        enc.pop("token_type_ids", None)
        out = model.model(**enc, output_hidden_states=True)
        n = self.cfg.num_layers
        layers = list(range(n + 1)) if layers is None else list(layers)

        def state(l):
            if l == n:
                return out.last_hidden_state[0, position]          # the model has already normalized this one
            h = out.hidden_states[l][0, position]
            return normalize(model, h if logit_lens else self.transform(h, l))

        head = model.get_output_embeddings().weight
        z = unembed(model, torch.stack([state(l).float().to(head.device if not head.is_meta else "cpu") for l in layers]))
        p, i = torch.softmax(z, -1).topk(topk)
        return [dict(layer=l, top=[(tok.decode([t]), round(q, 4)) for t, q in zip(ii, pp)])
                for l, ii, pp in zip(layers, i.tolist(), p.tolist())]


def normalize(model, h: torch.Tensor) -> torch.Tensor:
    """The model's final norm, in float32."""
    norm = model.model.norm
    return norm(h.float() if norm.weight.is_meta else h.to(norm.weight.device).float()).float()


def unembed(model, h: torch.Tensor) -> torch.Tensor:
    """The model's output layer, in float32. After normalize() alone, this is the logit lens.

    Bilge loads in bfloat16, where logits near 20 can only move in steps of 0.125. That is enough to tie
    neighbouring guesses and to shift probabilities by up to 13%. The weights are converted in slices to save memory."""
    head = model.get_output_embeddings()
    w = head.weight
    if w.is_meta:                                                   # offloaded by accelerate: only the module can load it
        return head(h.to(w.dtype)).float()
    h = h.to(w.device).float()
    z = torch.cat([torch.nn.functional.linear(h, w[i:i + 16384].float()) for i in range(0, w.shape[0], 16384)], -1)
    return z if head.bias is None else z + head.bias.float()
