"""
Turn a typed word like 'la2ma4' into a one-row stimuli table.
"""

import re

import pandas as pd

TONE_MARKS = {
    "a": "āáǎà",
    "e": "ēéěè",
    "i": "īíǐì",
    "o": "ōóǒò",
    "u": "ūúǔù",
}

SYLLABLE = re.compile(r"([a-z]+)([1-5])")


def mark_tone(syllable, tone):
    """
    Add the tone mark, e.g. ('la', 2) -> 'lá'.
    Tone 5 (netural) has no mark.
    """
    if tone == 5:
        return syllable
    if "a" in syllable:
        vowel = "a"
    elif "e" in syllable:
        vowel = "e"
    elif "ou" in syllable:
        vowel = "o"
    else:
        vowel = [c for c in syllable if c in "iou"][-1]
    return syllable.replace(vowel, TONE_MARKS[vowel][tone - 1], 1)


def word_to_stimuli(word):
    """
    'la2ma4' -> table with trial=1, tone_code = 'T2+T4', pinyin='lámà'.
    """
    word = word.strip().lower()
    parts = SYLLABLE.findall(word)
    if not parts or "".join(s + t for s, t in parts) != word or len(parts) > 2:
        raise ValueError(
            f"Can't read {word!r}. Type one or two syllables, each with a "
            "tone number 1-5, e.g. la2ma4 or ma3."
        )
    return pd.DataFrame(
        {
            "trial": [1],
            "tone_code": ["+".join(f"T{t}" for _, t in parts)],
            "pinyin": ["".join(mark_tone(s, int(t)) for s, t in parts)],
        }
    )
