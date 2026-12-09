import argparse

import parselmouth
from parselmouth.praat import call

from mandarin_tone_analyzer.stimuli import load_stimuli


def auto_segment(wav_path, stimuli, out_path, silence_db=-25, min_silence=0.3, min_sound=0.1):
    snd = parselmouth.Sound(wav_path)
    tg = call(
        snd, "To TextGrid (silences)", 100, 0.0, silence_db, min_silence, min_sound, "", "token"
    )
    n = call(tg, "Get number of intervals", 1)
    tokens = [i for i in range(1, n + 1) if call(tg, "Get label of interval", 1, i) == "token"]
    print(f"Found {len(tokens)} tokens, expected {len(stimuli)}")

    if len(tokens) != len(stimuli):
        print("WARNING: count mismatch, saving unlabelled draft for manual correction")
    else:
        for interval, label in zip(tokens, stimuli["tone_code"]):
            call(tg, "Set interval text", 1, interval, label)

    call(tg, "Save as text file", out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto-segment a la-ma recording.")
    parser.add_argument("wav", help="input audio, e.g. data/raw/EMMA_errors_nonlex.wav")
    parser.add_argument("stimuli", help="stimuli CSV, e.g. config/stimuli_errors.csv")
    parser.add_argument("out", help="output TextGrid path")
    args = parser.parse_args()

    stimuli = load_stimuli(args.stimuli)
    auto_segment(args.wav, stimuli, args.out)
