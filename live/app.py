# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Yusuf Öztop. Part of Odak, https://huggingface.co/ysfztp/odak-bilge-lenses
"""Odak live: the Odak page plus one endpoint, /trace, that reads a visitor's own sentence layer by layer.

Runs Bilge-9B-base (gated: the Space needs a secret called HF_TOKEN that may read it) and the lenses from
ysfztp/odak-bilge-lenses on ZeroGPU. The sentence is not stored.
Built with Bilge, https://bilge.gov.tr/license"""
import os, re, sys
from pathlib import Path

import spaces                                                      # first: it prepares PyTorch for ZeroGPU
import torch
from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from gradio import Server
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("ODAK_MODEL", "BILGEM-AI/Bilge-9B-base")
REVISION = os.environ.get("ODAK_MODEL_REVISION", "e7579703dd60b6ad3b97630560cc4840f7ba755b")    # the version the lenses were trained on
LENSES = os.environ.get("ODAK_LENSES", "ysfztp/odak-bilge-lenses")
HERE = Path(__file__).parent

release = LENSES if Path(LENSES).is_dir() else snapshot_download(LENSES, allow_patterns=["config.json", "lens_loader.py", "lenses/*"])
sys.path.insert(0, str(release))
from engine import Engine                                          # noqa: E402
from lens_loader import TunedLens, normalize, unembed              # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
several = torch.cuda.is_available() and torch.cuda.device_count() > 1
where = {"revision": None if Path(MODEL).is_dir() else REVISION}
tokenizer = AutoTokenizer.from_pretrained(MODEL, **where)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="auto" if several else None, **where)
if not several:
    model = model.to(device)
lenses = {v: TunedLens.from_pretrained(str(release), variant=v, dtype=torch.float16, device="cpu" if several else device) for v in ("mix", "tr", "en")}
engine = Engine(model, tokenizer, lenses, normalize, unembed)
engine.pack([0], {}, (torch.tensor([0]), torch.tensor([1.0])))     # loads the word lists now, not during the first visit


@spaces.GPU(duration=15)
def on_gpu(ids):
    return engine.compute(ids)


app = Server(title="Odak live", docs_url=None, redoc_url=None)


@app.api(name="trace", concurrency_limit=4)
def trace(text: str) -> dict:
    """Top three guesses for the next token after every token of `text`, at each layer, through four lenses."""
    return engine.read(text, on_gpu)


page = (HERE / "page/index.html").read_text(encoding="utf-8").replace("<html ", '<html data-live="here" ', 1)
app.mount("/assets", StaticFiles(directory=HERE / "page/assets"))
app.mount("/data", StaticFiles(directory=HERE / "page/data"))


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    # While the Space is private, Hugging Face opens it with ?__sign=... and answers 404 to every file asked for without that key.
    key = request.query_params.get("__sign", "")
    return re.sub(r'((?:href|src)="assets/[^"?]+)"', rf'\1?__sign={key}"', page) if re.fullmatch(r"[\w.-]+", key, re.ASCII) else page


if __name__ == "__main__":
    app.launch(show_error=True)
