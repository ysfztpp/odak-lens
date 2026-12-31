# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Yusuf Öztop. Part of Odak, https://huggingface.co/ysfztp/odak-bilge-lenses
"""Reads one sentence through Bilge-9B-base with the logit lens and the three Odak lenses.

The answer has the same shape as an example in the page's data/demo.json, plus its own small vocabulary."""
from __future__ import annotations
import time
import torch
from lang_tags import tag

LENSES = ("logit", "mix", "tr", "en")
TOP = 3


class Engine:
    def __init__(self, model, tokenizer, lenses, normalize, unembed, max_tokens=40):
        self.model, self.tok, self.lenses = model.eval(), tokenizer, lenses
        self.normalize, self.unembed = normalize, unembed          # the release's own readout, from lens_loader.py
        self.layers, self.max_tokens = model.config.num_hidden_layers, max_tokens

    def check(self, text):
        """Token ids of the sentence, or the reason it can't be read."""
        text = str(text or "").strip()
        if not text:
            return None, {"error": "empty"}
        ids = self.tok(text)["input_ids"]
        if len(ids) > self.max_tokens:
            return None, {"error": "long", "tokens": len(ids), "limit": self.max_tokens}
        return ids, None

    @torch.no_grad()
    def compute(self, ids):
        """The part that needs the GPU: top guesses of every lens at every layer and position, and the model's own."""
        dev = self.model.get_input_embeddings().weight.device
        out = self.model.model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True)
        home = self.model.get_output_embeddings().weight.device
        H = torch.stack([out.hidden_states[l][0].to(home).float() for l in range(self.layers)])            # [layer, token, d]
        guesses = {}
        for name in LENSES:
            if name == "logit":
                Z = H
            else:
                t = self.lenses[name].translators
                Z = torch.stack([H[l] + torch.nn.functional.linear(H[l], t[l].weight.to(home).float(), t[l].bias.to(home).float())
                                 for l in range(self.layers)])
            p, i = torch.softmax(self.unembed(self.model, self.normalize(self.model, Z.flatten(0, 1))), -1).topk(TOP)
            guesses[name] = (i.view(self.layers, len(ids), TOP).cpu(), p.view(self.layers, len(ids), TOP).cpu())
        p, i = torch.softmax(self.unembed(self.model, out.last_hidden_state[0, -1:]), -1).topk(TOP)
        return guesses, (i[0].cpu(), p[0].cpu())

    def pack(self, ids, guesses, final):
        vocab, at = [], {}

        def word(t):
            if t not in at:
                s = self.tok.decode([t])
                at[t] = len(vocab)
                vocab.append({"s": s, "lang": tag(s)})
            return at[t]

        def pairs(i, p):
            return [[word(t), round(q, 3)] for t, q in zip(i, p)]

        readouts = {}
        for name, (i, p) in guesses.items():
            i, p = i.tolist(), p.tolist()
            readouts[name] = [[pairs(i[l][t], p[l][t]) for l in range(self.layers)] for t in range(len(ids))]
        return {"tokens": [self.tok.decode([t]) for t in ids], "focus": len(ids) - 1, "final": pairs(final[0].tolist(), final[1].tolist()),
                "readouts": readouts, "vocab": vocab}

    def read(self, text, gpu=None):
        t0 = time.perf_counter()
        ids, problem = self.check(text)
        if problem:
            return problem
        guesses, final = (gpu or self.compute)(ids)
        return {**self.pack(ids, guesses, final), "seconds": round(time.perf_counter() - t0, 2)}
