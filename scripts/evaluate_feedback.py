"""
Evaluate the tone tips: how many real errors are caught,
how many correct sounds are flagged.

Errors set: target = tone_code, what was said = percevied_tone (per syllable).
A sound counts as flagged when it gets a tone tip (movement_sentence is not None).
"""

import argparse

import pandas as pd
from sklearn.metrics import roc_auc_score

from mandarin_tone_analyzer.alignment import run_alignment
from mandarin_tone_analyzer.analyze import score_table
from mandarin_tone_analyzer.feedback import movement_sentence, tips_score
from mandarin_tone_analyzer.pitch import run_pitch
from mandarin_tone_analyzer.score import curve_distance, shape_points, word_score


def evaluate_score(df, native_f0):
    """
    Word score on the errors set: do wrong words get lower scores?
    """
    words = []
    for word_id, word in df.groupby("word_id"):
        word = word.sort_values("position")
        tone_code = word["tone_code"].iloc[0]
        if len(word) != tone_code.count("+") + 1:
            continue  # a syllable was unusable, so there is no full curve
        rows = [row for _, row in word.iterrows()]
        tips = tips_score(rows)
        shape = shape_points(curve_distance(word, native_f0, tone_code))
        words.append(
            {
                "wrong": word["is_error"].any(),
                "tips": tips,
                "shape": shape,
                "score": word_score(tips, shape),
            }
        )
    words = pd.DataFrame(words).dropna(subset=["score"])
    print(f"\nWords scored: {len(words)}({words['wrong'].sum()} wrong)")
    print(words.groupby("wrong")[["score", "tips", "shape"]].mean().round(1))
    for col in ["score", "tips", "shape"]:
        ok = words[col].notna()
        auc = roc_auc_score(words.loc[ok, "wrong"], -words.loc[ok, col].astype(float))
        print(f"{col} AUC (wrong words score lower): {auc:.2f} (n={ok.sum()})")


def evaluate(wav, textgrid, stimuli_csv, native_f0, native_align):
    stimuli = pd.read_csv(stimuli_csv)
    f0 = run_pitch(textgrid, wav)
    align = run_alignment(wav, f0)
    df = score_table(f0, native_f0, align, native_align, stimuli)
    df = df[df["usable"]].copy()

    perceived = stimuli["perceived_tone"].str.strip().to_numpy()[df["word_id"]]
    df["said"] = [p.split("+")[pos - 1] for p, pos in zip(perceived, df["position"])]

    # First T3 of T3+T3 said as a full dip = missing sandhi (own labelling rule).
    # Still heard as T3, so it is not in percevied_tone; we take it from produced_error.
    produced = stimuli["produced_error"].fillna("").to_numpy()[df["word_id"]]
    no_sandhi = (
        (df["tone_code"] == "T3+T3")
        & (df["position"] == 1)
        & pd.Series(produced, index=df.index).str.contains("dipping", case=False)
    )
    df.loc[no_sandhi, "said"] = "T3 no sandhi"

    df["is_error"] = df["said"] != df["tone"]
    df["flagged"] = df.apply(movement_sentence, axis=1).notna()
    evaluate_score(df, native_f0)
    print(df[df["is_error"]].groupby(["tone", "said"])["flagged"].agg(["sum", "count"]))

    table = df.groupby(["tone", "is_error"])["flagged"].agg(["sum", "count"])
    table["rate"] = (table["sum"] / table["count"]).round(2)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    parser.add_argument("textgrid")
    parser.add_argument("stimuli")
    parser.add_argument("native_f0")
    parser.add_argument("native_align")
    args = parser.parse_args()
    print(
        evaluate(
            args.wav,
            args.textgrid,
            args.stimuli,
            pd.read_csv(args.native_f0),
            pd.read_csv(args.native_align),
        )
    )


if __name__ == "__main__":
    main()
