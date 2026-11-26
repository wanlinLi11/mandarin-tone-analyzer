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

def duration_ratio(df):
    di = df[df["tone_code"].str.contains("+", regex=False)]
    di = di.assign(token=(di["position"] == 1).cumsum())
    wide = di.pivot(index="token", columns="position", values="dur_ms")
    wide["tone_code"] = di.groupby("token")["tone_code"].first()
    wide["ratio_syl1"] = wide[1] / (wide[1] + wide[2])
    return wide 
            

if __name__ == "__main__":
    df = pd.read_csv('data/processed/f0_EMMA_native_nonlex.csv')
    df = add_duration(df)
    df = add_context(df)
    ratios = duration_ratio(df)
    print(df.groupby(["tone", "context"]) ["dur_ms"].describe().round(0))
    print(ratios.groupby("tone_code")["ratio_syl1"].agg(["mean", "count"]).round(2))
    