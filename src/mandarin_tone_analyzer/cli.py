"""
Command-line tool for learners: check one recording and get tips.
"""

import argparse
import tempfile
from pathlib import Path

import pandas as pd

from mandarin_tone_analyzer.analyze import analyze_wav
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
        native_f0 = pd.read_csv(args.native_f0)
        native_align = pd.read_csv(args.native_align)
        if args.stimuli:
            report = analyze_wav(
                args.wav,
                args.stimuli,
                native_f0,
                native_align,
            )
        else:
            try:
                table = word_to_stimuli(args.word)
            except ValueError as err:
                check.error(str(err))
            with tempfile.TemporaryDirectory() as tmp:
                stimuli_csv = str(Path(tmp) / "word.csv")
                table.to_csv(stimuli_csv, index=False)
                report = analyze_wav(
                    args.wav,
                    stimuli_csv,
                    native_f0,
                    native_align,
                )
        print(report)
