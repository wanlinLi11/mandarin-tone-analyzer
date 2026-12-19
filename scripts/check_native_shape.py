"""
How far is each native word from the native average of the same word?

Leave-one-out: each word is compared with the average of the OTHER
repetitions, so it is not compared with itself. Used to choose the scale
of the shape part of the score (from native data, not the errors set).
"""

import numpy as np
import pandas as pd

from mandarin_tone_analyzer.plot import centred_curves

df = pd.read_csv("data/processed/f0_EMMA_native_nonlex.csv").sort_values("start")

# A new word starts when the position does not go up, or the tone code changes.
new_word = (df["position"] <= df["position"].shift()) | (df["tone_code"] != df["tone_code"].shift())
df["word_id"] = new_word.cumsum()

rows = []
for word_id, word in df.groupby("word_id"):
    if not word["usable"].all():
        continue
    code = word["tone_code"].iloc[0]
    others = df[df["word_id"] != word_id]
    you, native_mean, _ = centred_curves(word, others, code)
    if len(you) != len(native_mean):
        continue
    rmse = np.sqrt(np.nanmean((you - native_mean) ** 2))
    rows.append(
        {
            "tone_code": code,
            "n_syllables": len(word),
            "rmse_st": rmse,
        }
    )

result = pd.DataFrame(rows)
print(f"native words used: {len(result)}")
print(result["rmse_st"].describe(percentiles=[0.5, 0.75, 0.9]).round(2))
print(result.groupby("n_syllables")["rmse_st"].median().round(2))
