"""
Evaluate the tone tips: how many real errors are caught,
how many correct sounds are flagged.

Errors set: target = tone_code, what was said = percevied_tone (per syllable).
A sound counts as flagged when it gets a tone tip (movement_sentence is not None).
"""

import argparse

import pandas as pd

from mandarin_tone_analyzer.alignment import run_alignment
from mandarin_tone_analyzer.analyze import score_table
from mandarin_tone_analyzer.feedback import movement_sentence
from mandarin_tone_analyzer.pitch import run_pitch


def evaluate(wav, textgrid, stimuli_csv, native_f0, native_align):
    stimuli = pd.read_csv(stimuli_csv)
    f0 = run_pitch(textgrid, wav)
    align = run_alignment(wav, f0)
    df = score_table(f0, native_f0, align, native_align, stimuli)
    df = df[df["usable"]].copy()

    perceived = stimuli["perceived_tone"].str.strip().to_numpy()[df["word_id"]]
    df["said"] = [p.split("+")[pos - 1] for p, pos in zip(perceived, df["position"])]

    # New: first T3 of T3+T3 said as a full dip = missing sandhi (own labelling rule).
    # still heard as T3, so it is not in percevied_tone; we take it from produced_error.
    produced = stimuli["produced_error"].fillna("").to_numpy()[df["word_id"]]
    no_sandhi = (
        (df["tone_code"] == "T3+T3")
        & (df["position"] == 1)
        & pd.Series(produced, index=df.index).str.contains("dipping", case=False)
    )
    df.loc[no_sandhi, "said"] = "T3 no sandhi"

    df["is_error"] = df["said"] != df["tone"]
    df["flagged"] = df.apply(movement_sentence, axis=1).notna()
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
