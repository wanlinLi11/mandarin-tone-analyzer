import pandas as pd
import parselmouth
from parselmouth.praat import call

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

if __name__ == "__main__":
    df = read_syllables("data/processed/EMMA_native_nonlex_checked.TextGrid")
    print(df.head(10))
    print(len(df), "syllables")
    print(df["tone"].value_counts())