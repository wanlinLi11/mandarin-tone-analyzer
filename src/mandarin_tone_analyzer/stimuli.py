import pandas as pd


def load_stimuli(path):
    df = pd.read_csv(path)

    # reindex makes sure column 1 exists even if every word has one syllable.
    tones = df["tone_code"].str.split("+", expand=True).reindex(columns=[0, 1])
    df["tone1"] = tones[0]
    df["tone2"] = tones[1]
    df["n_syllables"] = df["tone2"].notna().map({True: 2, False: 1})
    if df.empty:
        raise ValueError(f"No stimuli found in {path}")
    if df["tone_code"].isna().any():
        raise ValueError(f"Missing tone_code in {path}")
    return df


if __name__ == "__main__":
    df = load_stimuli("config/stimuli_nonlex.csv")
    print(df.head(15))
    print(df["tone_code"].value_counts().sort_values())
    print(df["n_syllables"].value_counts())
