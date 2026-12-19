import argparse
import logging

import parselmouth
from parselmouth.praat import call

from mandarin_tone_analyzer.stimuli import load_stimuli

logger = logging.getLogger(__name__)


def insert_boundary(tg, tier, t):
    """Insert a boundary unless one already exists at time t."""
    try:
        call(tg, "Insert boundary", tier, t)
    except parselmouth.PraatError:
        pass  # boundary already there, nothing to do


def add_syllable_tier(snd, tg, tokens, stimuli, lo=0.3, hi=0.7, band=(1000, 5000), offset=0.038):
    """Tier 2: split two-syllable tokens at the high-band intensity dip of the nasal (own choice).

    offset: move the split earlier by this many seconds, because the dip lies in the middle of the
    "m", while the hand boundary is at its start (calibrated on native set).
    """
    call(tg, "Insert interval tier", 2, "syllable")
    high = call(snd, "Filter (pass Hann band)", band[0], band[1], 100)
    intensity = high.to_intensity()
    times = intensity.xs()
    values = intensity.values[0]
    for interval, n_syl in zip(tokens, stimuli["n_syllables"]):
        start = call(tg, "Get start time of interval", 1, interval)
        end = call(tg, "Get end time of interval", 1, interval)
        insert_boundary(tg, 2, start)
        insert_boundary(tg, 2, end)
        if n_syl == 1:
            i = call(tg, "Get interval at time", 2, (start + end) / 2)
            call(tg, "Set interval text", 2, i, "ma")
        else:
            dur = end - start
            window = (times > start + lo * dur) & (times < start + hi * dur)
            if window.any():
                split = times[window][values[window].argmin()] - offset
            else:
                logger.warning(f"no intensity frames at {start:.2f} s, using midpoint")
                split = (start + end) / 2
            insert_boundary(tg, 2, float(split))
            for t, label in [((start + split) / 2, "la"), ((split + end) / 2, "ma")]:
                i = call(tg, "Get interval at time", 2, float(t))
                call(tg, "Set interval text", 2, i, label)


def auto_segment(
    wav_path, stimuli, out_path, silence_db=-25, min_silence=0.3, min_sound=0.1, strict=False
):
    snd = parselmouth.Sound(wav_path)
    tg = call(
        snd, "To TextGrid (silences)", 100, 0.0, silence_db, min_silence, min_sound, "", "token"
    )
    n = call(tg, "Get number of intervals", 1)
    tokens = [i for i in range(1, n + 1) if call(tg, "Get label of interval", 1, i) == "token"]
    logger.info(f"Found {len(tokens)} tokens, expected {len(stimuli)}")

    if len(tokens) != len(stimuli):
        call(tg, "Save as text file", out_path)
        msg = f"Found {len(tokens)} tokens but expected {len(stimuli)}; draft saved to {out_path}"
        if strict:
            raise ValueError(msg)
        logger.warning(msg)
        return

    for interval, label in zip(tokens, stimuli["tone_code"]):
        call(tg, "Set interval text", 1, interval, label)

    add_syllable_tier(snd, tg, tokens, stimuli)
    call(tg, "Save as text file", out_path)
    logger.info(f"Saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto-segment a la-ma recording.")
    parser.add_argument("wav", help="input audio, e.g. data/raw/EMMA_errors_nonlex.wav")
    parser.add_argument("stimuli", help="stimuli CSV, e.g. config/stimuli_errors.csv")
    parser.add_argument("out", help="output TextGrid path")
    args = parser.parse_args()

    stimuli = load_stimuli(args.stimuli)
    auto_segment(args.wav, stimuli, args.out)
