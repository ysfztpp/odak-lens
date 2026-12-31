# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Yusuf Öztop. Part of Odak, https://huggingface.co/ysfztp/odak-bilge-lenses
"""Language tag of a vocabulary string for the explorer's colouring: tr, en, both or other.

Fixes two mistakes of the first version: Python lowercases 'İ' to 'i' plus a combining dot, so Turkish words that start
with 'İ' were not found in the Turkish word list; and 'ç/ö/ü' alone were taken as Turkish although French and German use
them too."""
from __future__ import annotations
from wordfreq import zipf_frequency

ONLY_TR = set("ğışĞİŞ")        # among Turkish, English, French and German, only Turkish has these letters
SHARED = set("çöüÇÖÜ")
# Turkish words that French or German use even more, found among the 15,000 most frequent Turkish words
TR_TOO = {"mont", "fil", "foto", "beste", "tat", "büro", "sera"}
STRIP = "\"'.,;:!?()[]“”‘’«»…-"


def tr_lower(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def tag(s: str) -> str:
    w = s.strip().strip(STRIP)
    if not any(c.isalpha() for c in w):
        return "other"
    if any(c in ONLY_TR for c in w):
        return "tr"
    if len(w) < 2:
        return "other"
    if tr_lower(w) in TR_TOO:
        return "tr"
    t, e = zipf_frequency(tr_lower(w), "tr"), zipf_frequency(w.lower(), "en")
    o = max(zipf_frequency(w.lower(), "fr"), zipf_frequency(w.lower(), "de"))
    if any(c in SHARED for c in w):
        if max(t, o) < 1.5:                  # a piece no word list knows: suffixes such as -ümüz are Turkish, 'çais' is not
            return "tr" if any(c in "öüÖÜ" for c in w) else "other"
        return "tr" if t + 0.7 >= o else "other"
    if max(e, t) < 1.5 or (max(e, t) < 4.5 and o > max(e, t) + 0.7):   # unknown piece, or a French/German word
        return "other"
    if e > t + 0.7:
        return "en"
    if t > e + 0.7:
        return "tr"
    return "both"
