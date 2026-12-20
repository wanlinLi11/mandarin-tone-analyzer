"""
Cut tone model clip per tone combination from the native recording.

Reads the word labels (e.g. "T2+T4") on the first tier of the checked TextGrid and
saves take N of every combination as e.g. T2-T4.wav in. the output folder.
"""

import argparse
import re
from pathlib import Path

import parselmouth
from parselmouth.praat import call

COMBO = re.compile(r"^T[1-5](\+T[1-5])?$")
PAD_S = 0.1


def word_intervals(textgrid, tier=1):
    """
    Return (label, start, end) for every labelled word interval on the tier.
    """
    tg = parselmouth.read(str(textgrid))
    n = call(tg, "Get number of intervals", tier)
    words = []
    for i in range(1, n + 1):
        label = call(tg, "Get label of interval", tier, i).strip()
        if COMBO.match(label):
            start = call(tg, "Get start time of interval", tier, i)
            end = call(tg, "Get end time of interval", tier, i)
            words.append((label, start, end))
    return words


def main():
    parser = argparse.ArgumentParser(description="Cut one model clip per tone combination.")
    parser.add_argument("wav", help="native recording, e.g. data/raw/EMMA_native_nonlex.wav")
    parser.add_argument("textgrid", help="checked TextGrid with word labels on tier 1")
    parser.add_argument("out", help="folder for the clips")
    parser.add_argument("--take", type=int, default=1, help="which repetition to use (1 = first)")
    parser.add_argument("--combo", help="only this combination, e.g. T2+T4")
    args = parser.parse_args()

    snd = parselmouth.Sound(args.wav)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    seen = {}
    for label, start, end in word_intervals(args.textgrid):
        seen[label] = seen.get(label, 0) + 1
        if seen[label] != args.take or (args.combo and label != args.combo):
            continue
        clip = snd.extract_part(
            from_time=max(0, start - PAD_S),
            to_time=min(snd.xmax, end + PAD_S),
            preserve_times=False,
        )
        clip.scale_peak(0.9)
        path = out / f"{label.replace('+', '-')}.wav"
        clip.save(str(path), "WAV")
        print(f"{label}: take {args.take}, {end - start:.2f} s -> {path}")

    print(f"\nTakes found per combination: {seen}")


if __name__ == "__main__":
    main()
