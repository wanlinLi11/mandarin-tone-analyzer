"""
Command-line tool for learners: check one recording and get tips.
"""

import argparse
from pathlib import Path

import pandas as pd

from mandarin_tone_analyzer.analyze import analyze_wav

NATIVE_F0 = Path("data/processed/f0_EMMA_native_nonlex.csv")
NATIVE_ALIGH = Path("data/processed/alignment_EMMA_native_nonlex.csv")


def main():
    parser = argparse.ArgumentParser(
        prog="tone-analyzer", description="Check your Mandarin Chinese tones."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="check one recording and get tips")
    check.add_argument("wav", help="your recording, e.g. data/raw/test_la2ma4_good.wav")
    check.add_argument("stimuli", help="stimuli csv, e.g. config/stimuli_la2ma4.csv")
    check.add_argument("--native-f0", default=NATIVE_F0, help="native F0 csv")
    check.add_argument("--native-align", default=NATIVE_ALIGH, help="native alignment scv")
    args = parser.parse_args()

    if args.command == "check":
        report = analyze_wav(
            args.wav,
            args.stimuli,
            pd.read_csv(args.native_f0),
            pd.read_csv(args.native_align),
        )
        print(report)
