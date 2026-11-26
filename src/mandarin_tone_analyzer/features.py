import pandas as pd


def add_context(df):
    df = df.copy()
    df["context"] = df.apply(
        lambda r: "monosyllable" if "+" not in r["tone_code"]
        else f"disyllable, syllable {r['position']}", axis=1
    )
    return df

def add_duration(df):
    df = df.copy()
    df["dur_ms"] = (df["end"] - df["start"]) * 1000
    return df

if __name__ == "__main__":
    df = pd.read_csv('data/processed/f0_EMMA_native_nonlex.csv')
    df = add_duration(df)
    df = add_context(df)
    print(df.groupby(["tone", "context"]) ["dur_ms"].describe().round(0))