import argparse

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call


def read_syllables(tg_path):
    tg = parselmouth.read(tg_path)
    rows = []
    n = call(tg, "Get number of intervals", 2)
    for i in range(1, n + 1):
        syl = call(tg, "Get label of interval", 2, i).strip()
        if not syl:  # skip empty syllables
            continue

        start = call(tg, "Get start time of interval", 2, i)
        end = call(tg, "Get end time of interval", 2, i)

        # find the token (tier 1) this syllable sits in
        tok = call(tg, "Get interval at time", 1, (start + end) / 2)
        tone_code = call(tg, "Get label of interval", 1, tok)
        tok_start = call(tg, "Get start time of interval", 1, tok)

        # 1st or 2nd syllable of the token?
        position = 1 if abs(start - tok_start) < 0.001 else 2
        tone = tone_code.split("+")[position - 1]

        rows.append(
            {
                "tone_code": tone_code,
                "syllable": syl,
                "position": position,
                "tone": tone,
                "start": start,
                "end": end,
            }
        )
    return pd.DataFrame(rows)


def extract_f0(
    wav_path, syllables, n_points=10, trim=0.1, floor=50, ceiling=500
):  # floor 50: recovers creaky T3/T4; lower risks octave errors
    snd = parselmouth.Sound(wav_path)
    pitch = snd.to_pitch_ac(
        time_step=0.005, pitch_floor=floor, pitch_ceiling=ceiling, voicing_threshold=0.3
    )

    f0_rows = []
    for _, row in syllables.iterrows():
        dur = row["end"] - row["start"]
        t0 = row["start"] + trim * dur  # skip first 10% of the syllable
        t1 = row["end"] - trim * dur  # skip last 10%

        times = np.linspace(t0, t1, n_points)
        f0_rows.append([pitch.get_value_at_time(t) for t in times])

    cols = [f"f0_{i + 1}" for i in range(n_points)]
    f0 = pd.DataFrame(f0_rows, columns=cols, index=syllables.index)
    return pd.concat([syllables, f0], axis=1)


def clean_f0(df, max_missing=3, max_st=5):
    df = df.copy()
    cols = [c for c in df.columns if c.startswith("f0_")]

    # flag points far from the syllable's median (tracking/octave errors)
    f0 = df[cols]
    median = f0.median(axis=1)
    st_from_median = 12 * np.log2(f0.div(median, axis=0))
    jumps = st_from_median.abs() > max_st

    df["n_jumps"] = jumps.sum(axis=1)
    df[cols] = f0.mask(jumps)

    df["n_missing"] = df[cols].isna().sum(axis=1)
    df["usable"] = df["n_missing"] <= max_missing
    df[cols] = df[cols].interpolate(axis=1, limit_direction="both")
    return df


def to_semitones(df):
    df = df.copy()
    f0_cols = [c for c in df.columns if c.startswith("f0_")]

    # Speaker reference = median F0 of all usable syllable
    ref = df.loc[df["usable"], f0_cols].stack().median()
    st = 12 * np.log2(df[f0_cols] / ref)
    st.columns = [c.replace("f0_", "st_") for c in f0_cols]
    df["ref_hz"] = ref
    return pd.concat([df, st], axis=1)


def run_pitch(textgrid, wav):
    """TextGrid + wav -> cleaned F0 table in semitones (two-pass speaker range)."""
    syl = read_syllables(textgrid)

    # pass 1: wide range, only to learn the speaker's range (Hirst 2011)
    df1 = extract_f0(wav, syl)
    q1, q3 = df1.filter(like="f0_").stack().quantile([0.25, 0.75])
    floor, ceiling = 0.75 * q1, 1.5 * q3

    # pass 2: speaker-specific range
    df = extract_f0(wav, syl, floor=floor, ceiling=ceiling)
    df = clean_f0(df)
    df = to_semitones(df)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract F0 per syllable.")
    parser.add_argument("textgrid", help="checked TextGrid")
    parser.add_argument("wav", help="input audio")
    parser.add_argument("out", help="output CSV")
    args = parser.parse_args()

    df = run_pitch(args.textgrid, args.wav)

    print("Usable syllables: ", df["usable"].sum(), "of", len(df))
    print(df.groupby("tone")["usable"].mean().round(2))
    print("\nJumps removed by tone: ")
    print(df.groupby("tone")["n_jumps"].sum())
    print(f"\nSpeaker reference: {df['ref_hz'].iloc[0]:.1f} Hz")

    df.to_csv(args.out, index=False)
    print("Saved F0 values to CSV file.")
