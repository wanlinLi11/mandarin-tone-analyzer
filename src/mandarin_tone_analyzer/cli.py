"""
Command-line tool for learners: check one recording and get tips.
"""

import argparse
import tempfile
import warnings
from pathlib import Path

import pandas as pd

from mandarin_tone_analyzer.analyze import analyze_wav, build_report, measure_wav, score_table
from mandarin_tone_analyzer.feedback import practise_positions, tips_score
from mandarin_tone_analyzer.plot import plot_learner_vs_native
from mandarin_tone_analyzer.score import curve_distance, shape_points, word_score
from mandarin_tone_analyzer.word import word_to_stimuli

NATIVE_F0 = Path("data/processed/f0_EMMA_native_nonlex.csv")
NATIVE_ALIGN = Path("data/processed/alignment_EMMA_native_nonlex.csv")


def main():
    parser = argparse.ArgumentParser(
        prog="tone-analyzer", description="Check your Mandarin Chinese tones."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="check one recording and get tips")
    check.add_argument("wav", help="your recording, e.g. data/raw/test_la2ma4_good.wav")
    what = check.add_mutually_exclusive_group(required=True)
    what.add_argument("--word", help="the word you said, with tone numbers, e.g. la2ma4")
    what.add_argument("--stimuli", help="stimuli csv for a recording of many words")
    check.add_argument("--native-f0", default=NATIVE_F0, help="native F0 csv")
    check.add_argument("--native-align", default=NATIVE_ALIGN, help="native alignment csv")
    args = parser.parse_args()

    if args.command == "check":
        warnings.simplefilter("ignore", RuntimeWarning)
        native_f0 = pd.read_csv(args.native_f0)
        native_align = pd.read_csv(args.native_align)
        if args.stimuli:
            print(analyze_wav(args.wav, args.stimuli, native_f0, native_align))
        else:
            try:
                table = word_to_stimuli(args.word)
            except ValueError as err:
                check.error(str(err))
            with tempfile.TemporaryDirectory() as tmp:
                stimuli_csv = str(Path(tmp) / "word.csv")
                table.to_csv(stimuli_csv, index=False)
                learner_f0, learner_align = measure_wav(args.wav, stimuli_csv)

            print(build_report(learner_f0, native_f0, learner_align, native_align, table))

            scored = score_table(learner_f0, native_f0, learner_align, native_align, table, None)
            rows = [row for _, row in scored.iterrows()]
            tone_code = table["tone_code"][0]

            score = word_score(
                tips_score(rows),
                shape_points(curve_distance(learner_f0, native_f0, tone_code)),
            )
            if score is not None:
                print(f"\nYour score for this word: {score} / 100")

            wav = Path(args.wav)
            plot_path = wav.with_name(f"{wav.stem}_pitch.png")
            plot_learner_vs_native(
                learner_f0,
                native_f0,
                tone_code,
                table["pinyin"][0],
                plot_path,
                practise=practise_positions(rows),
            )
            print(f"\nPicture of your pitch saved to: {plot_path}")
