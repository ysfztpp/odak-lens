# Odak

**How does a language model arrive at its answer?** Odak (Turkish for "focus") lets you watch [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base), a Turkish-first language model, change its guess for the next word from layer to layer.

[**Open the demo**](https://huggingface.co/spaces/ysfztp/odak?lang=en) | [Lenses on Hugging Face](https://huggingface.co/ysfztp/odak-bilge-lenses) | [Türkçe](README_TR.md)

[![The Odak page: an unfinished Turkish sentence, the word the model adds, and 36 columns for the 36 layers](assets/odak-en.png)](https://huggingface.co/spaces/ysfztp/odak?lang=en)

*"It will be very cold tomorrow, so take a thick …": the model leans towards a blanket (battaniye) before it settles on a coat (mont).*

A 47-second introduction, in Turkish:

https://github.com/user-attachments/assets/90afe58d-9dc2-45ca-a910-c13032cb768d

## What is in here

| | |
|---|---|
| `lens_loader.py` | Loads a lens and returns the guesses of every layer. One file. |
| `example.py` | Prints those guesses for your own sentence |
| `train_lens.py` | Trains a tuned lens for all 36 layers on one 16 GB GPU |
| `evaluate_lens.py` | Measures how close each lens gets to the model's final prediction |
| `evaluation/` | The measured numbers |
| `live/` | The server behind the demo's sentence box |

The weights are on Hugging Face: three tuned lenses, trained on Turkish, on English and on both.

## Use it

Accept the license of [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) first. In 8-bit the model fits on a 16 GB GPU.

```bash
pip install -r requirements.txt
hf auth login
python example.py "Karnım çok"
```

```python
from lens_loader import TunedLens

lens = TunedLens.from_pretrained("ysfztp/odak-bilge-lenses", variant="mix")   # or "tr", "en"
for row in lens.trace(model, tokenizer, "Karnım çok", topk=3):
    print(row["layer"], row["top"])
```

## Keep in mind

- A lens shows what can be read from a layer, not what the model uses.
- A tuned lens is trained to match the model's final guess, so it can hide traces of another language on the way. Check with the logit lens too (`logit_lens=True`).
- The guesses are model output and can be wrong.

The [model page](https://huggingface.co/ysfztp/odak-bilge-lenses/blob/main/README_EN.md) has the method, all measurements and the limits.

## Cite

```bibtex
@software{oztop2026odak,
  author  = {Öztop, Yusuf},
  title   = {Odak: Tuned Lenses for Bilge-9B-base},
  year    = {2026},
  version = {1.0},
  doi     = {10.5281/zenodo.25833097},
  url     = {https://huggingface.co/ysfztp/odak-bilge-lenses}
}
```

Tuned lenses: [Belrose et al. (2023)](https://arxiv.org/abs/2303.08112). Logit lens: [nostalgebraist (2020)](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). Latent language: [Wendler et al. (2024)](https://aclanthology.org/2024.acl-long.820). Training text: [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100).

## License

**Code:** [Apache 2.0](LICENSE). You may use and change it. If you pass it on, you must keep the copyright line, the license and the [NOTICE](NOTICE) file, and mark the files you changed.

**Lens weights** (on Hugging Face): Bilge Community License 1.0.

**Not covered by these licenses:** the name Odak, its logo, the design and texts of the demo page, and the pictures in `assets/`. © 2026 Yusuf Öztop, all rights reserved.

**Built with Bilge — https://bilge.gov.tr/license**. Odak is an independent project, not affiliated with or endorsed by TÜBİTAK or TÜBİTAK BİLGEM.

[Yusuf Öztop](https://www.linkedin.com/in/yusufoztop)
