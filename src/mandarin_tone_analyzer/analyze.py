"""Turn a learner's measurements into a teacher-style report"""

import argparse
import tempfile
from pathlib import Path

import pandas as pd

from mandarin_tone_analyzer.alignment import run_alignment
from mandarin_tone_analyzer.feedback import feedback_for_word
from mandarin_tone_analyzer.pitch import run_pitch
from mandarin_tone_analyzer.scoring import (
    add_shape_z,
    add_t1_late,
    add_t1_late_ref,
    add_t2_low,
    add_t2_low_ref,
    add_t2_rise,
    add_t2_rise_ref,
    add_t3_full_low,
    add_t3_low,
    add_t3_low_ref,
    add_t4_fall,
    add_t4_fall_ref,
    add_zscore,
    build_reference,
    score_duration,
    score_shape,
    score_timing,
)
from mandarin_tone_analyzer.segment import auto_segment
from mandarin_tone_analyzer.stimuli import load_stimuli


def add_word_info(df, stimuli):
    """ "Add word_id and pinyin to each sound, matching words to stimuli by order"""
    df = df.sort_values("start").reset_index(drop=True)
    df["word_id"] = (df["position"] == 1).cumsum() - 1
    n_words = df["word_id"].max() + 1
    if n_words != len(stimuli):
        raise ValueError(f"Found {n_words} words but {len(stimuli)} stimuli: check the recording")
    df["pinyin"] = stimuli["pinyin"].str.strip().to_numpy()[df["word_id"]]
    return df


def score_table(learner, native, learner_align, native_align, stimuli, baseline=None):
    """Score a learner against the native reference and return the full report"""
    native_z = add_zscore(native)
    ref = build_reference(native_z)
    df = add_word_info(add_zscore(learner, baseline), stimuli)
    df = score_shape(df, ref)
    df = add_shape_z(df, score_shape(native_z, ref))
    df = score_duration(df, native_z)
    df = score_timing(df, learner_align, native_align)
    df = add_t2_rise(df, learner_align)
    df = add_t2_rise_ref(df, add_t2_rise(native_z, native_align))
    df = add_t2_low(df, learner_align)
    df = add_t2_low_ref(df, add_t2_low(native_z, native_align))
    df = add_t4_fall(df, learner_align)
    df = add_t4_fall_ref(df, add_t4_fall(native_z, native_align))
    df = add_t3_low(df, learner_align)
    df = add_t3_low_ref(df, add_t3_low(native_z, native_align))
    df = add_t3_full_low(df)
    df = add_t1_late(df)
    df = add_t1_late_ref(df, add_t1_late(native_z))
    return df


def build_report(learner, native, learner_align, native_align, stimuli, baseline=None):
    """Turn the scored table inot the teacher-style text report."""
    df = score_table(learner, native, learner_align, native_align, stimuli, baseline)
    reports = []
    for _, word in df.groupby("word_id"):
        rows = [row for _, row in word.iterrows()]
        reports.append(feedback_for_word(rows, word["pinyin"].iloc[0]))
    return "\n\n".join(reports)


def measure_wav(wav, stimuli_csv, textgrid=None, checked=False):
    """Learner wav -> (pitch table, alignment table)

    checked=False: make a draft TextGrid automatically
    (syllable splits are a rough draft).
    checked=True: use the hand-checked TextGrid given in `textgrid` as it is.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tg = textgrid or str(Path(tmp) / "auto.TextGrid")
        if not checked:
            auto_segment(wav, load_stimuli(stimuli_csv), tg, strict=True)
        learner_f0 = run_pitch(tg, wav)
        learner_align = run_alignment(wav, learner_f0)
    return learner_f0, learner_align


def analyze_wav(
    wav, stimuli_csv, native_f0, native_align, textgrid=None, checked=False, baseline=None
):
    """Learner wav -> feedback report."""
    learner_f0, learner_align = measure_wav(wav, stimuli_csv, textgrid, checked)
    return build_report(
        learner_f0,
        native_f0,
        learner_align,
        native_align,
        pd.read_csv(stimuli_csv),
        baseline=baseline,
    )


def main():
    parser = argparse.ArgumentParser(description="Make a feedback report for a learner recording.")
    parser.add_argument("wav", help="learner recording, e.g. data/raw/EMMA_errors_nonlex.wav")
    parser.add_argument("stimuli", help="stimuli csv in recording order")
    parser.add_argument("native_f0", help="native F0 csv (from pitch.py)")
    parser.add_argument("native_align", help="native alignment csv (from alignment.py)")
    parser.add_argument("--textgrid", help="optional path to keep the automatic TextGrid")
    parser.add_argument(
        "--checked", action="store_true", help="use --textgrid as a hand-checked TextGrid"
    )
    parser.add_argument("--baseline", help="f0 CSV of a longer recording of the same speaker")
    args = parser.parse_args()

    report = analyze_wav(
        args.wav,
        args.stimuli,
        pd.read_csv(args.native_f0),
        pd.read_csv(args.native_align),
        textgrid=args.textgrid,
        checked=args.checked,
        baseline=pd.read_csv(args.baseline) if args.baseline else None,
    )
    print(report)


if __name__ == "__main__":
    main()
