import pandas as pd
import parselmouth
from parselmouth.praat import call
import numpy as np

def read_syllables(tg_path):
    tg = parselmouth.read(tg_path)
    rows = []
    n = call(tg,"Get number of intervals", 2)
    for i in range(1, n+1):
        syl = call(tg,"Get label of interval", 2, i).strip()
        if not syl:         # skip empty syllables
            continue

        start = call(tg, "Get start time of interval", 2, i)
        end = call(tg, "Get end time of interval", 2, i)

        # find the token (tier 1) this syllable sits in
        tok = call(tg, "Get interval at time", 1, (start + end)/2)
        tone_code = call(tg, "Get label of interval", 1, tok)
        tok_start = call(tg, "Get start time of interval", 1, tok)

        # 1st or 2nd syllable of the token?
        position = 1 if abs(start - tok_start) < 0.001 else 2
        tone = tone_code.split("+")[position - 1]

        rows.append({"tone_code": tone_code, 
                     "syllable": syl,
                     "position": position,
                     "tone": tone,
                     "start": start,
                     "end": end})
    return pd.DataFrame(rows)

def extract_f0(wav_path, syllables, n_points = 10, trim = 0.1, floor = 50, ceiling = 500):
    snd = parselmouth.Sound(wav_path)
    pitch = snd.to_pitch_ac(time_step = 0.005, pitch_floor = floor, pitch_ceiling = ceiling, voicing_threshold = 0.3)

    f0_rows = []
    for _, row in syllables.iterrows():
        dur = row["end"] - row["start"]
        t0 = row["start"] + trim * dur      # skip first 10% of the syllable
        t1 = row["end"] - trim * dur        # skip last 10%

        times = np.linspace(t0, t1, n_points)
        f0_rows.append([pitch.get_value_at_time(t) for t in times])

    cols = [f"f0_{i+1}" for i in range(n_points)]
    f0 = pd.DataFrame(f0_rows, columns = cols, index = syllables.index)
    return pd.concat([syllables, f0], axis = 1)

def clean_f0(df, max_missing = 3):
    df = df.copy()
    cols = [c for c in df.columns if c.startswith("f0_")]
    df["n_missing"] = df[cols].isna().sum(axis=1)
    df["usable"] = df["n_missing"] <= max_missing
    df[cols] = df[cols].interpolate(axis=1, limit_direction = "both")
    return df


if __name__ == "__main__":
    syl = read_syllables("data/processed/EMMA_native_nonlex_checked.TextGrid")
    df = extract_f0("data/raw/EMMA_native_nonlex.wav", syl)
    print(df.head())
    print("Missing F0 values:", df.filter(like="f0_").isna().sum().sum())
    
    missing = df.filter(like = "f0_").isna()
    print("\nMissing by tones.")
    print(missing.sum(axis=1).groupby(df["tone"]).sum())
    print("\nMissing by points: ")
    print(missing.sum())

    df = clean_f0(df)
    print("\nUsable syllables: ", df["usable"].sum(), "of", len(df))
    print(df.groupby("tone")["usable"].mean().round(2))

    df.to_csv("data/processed/f0_EMMA_native_nonlex.csv", index = False)
    print("Saved F0 values to CSV file.")


