# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Yusuf Öztop. Part of Odak, https://huggingface.co/ysfztp/odak-bilge-lenses
"""Print the three best guesses of every layer for an unfinished sentence. Needs a 16 GB GPU and access to Bilge-9B-base."""
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from lens_loader import TunedLens

text = sys.argv[1] if len(sys.argv) > 1 else "Karnım çok"
model_id = "BILGEM-AI/Bilge-9B-base"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="auto",
                                             quantization_config=BitsAndBytesConfig(load_in_8bit=True))
lens = TunedLens.from_pretrained("ysfztp/odak-bilge-lenses", variant="mix")      # or "tr", "en"
for row in lens.trace(model, tokenizer, text, topk=3):
    print(row["layer"], row["top"])
