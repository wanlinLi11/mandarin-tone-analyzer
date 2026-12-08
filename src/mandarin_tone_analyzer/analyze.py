"""Turn a learner's measurements into a teacher-style report"""

import argparse

import pandas as pd

from mandarin_tone_analyzer.feedback import feedback_for_word
from mandarin_tone_analyzer.scoring import add_zscore, score_duration, score_timing


def add_word_info(df, stimuli):
    """ "Add word_id and pinyin to each sound, matching words to stimuli by order"""
    df = df.sort_values("start").reset_index(drop=True)
    df["word_id"] = (df["position"] == 1).cumsum() - 1
    n_words = df["word_id"].max() + 1
    if n_words != len(stimuli):
        raise ValueError(f"Found {n_words} words but {len(stimuli)} stimuli: check the recording")
    df["pinyin"] = stimuli["pinyin"].str.strip().to_numpy()[df["word_id"]]
    return df


def build_report(learner, native, learner_align, native_align, stimuli):
    """Score a learner against the native reference and return the full report"""
    df = add_word_info(add_zscore(learner), stimuli)
    df = score_duration(df, add_zscore(native))
    df = score_timing(df, learner_align, native_align)
    reports = []
    for _, word in df.groupby("word_id"):
        rows = [row for _, row in word.iterrows()]
        reports.append(feedback_for_word(rows, word["pinyin"].iloc[0]))
    return "\n\n".join(reports)


def main():
    parser = argparse.ArgumentParser(description="Make a feedback report for a learner recording.")
    parser.add_argument("learner_f0", help="learner F0 csv (from pitch.py)")
    parser.add_argument("native_f0", help="native F0 csv")
    parser.add_argument("learner_align", help="learner alignment csv")
    parser.add_argument("native_align", help="native alignment csv")
    parser.add_argument("stimuli", help="stimuli csv in recording order")
    args = parser.parse_args()

    report = build_report(
        pd.read_csv(args.learner_f0),
        pd.read_csv(args.native_f0),
        pd.read_csv(args.learner_align),
        pd.read_csv(args.native_align),
        pd.read_csv(args.stimuli),
    )
    print(report)


if __name__ == "__main__":
    main()
