import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def add_context(df):
    df = df.copy()
    df["context"] = df.apply(
        lambda r: (
            "monosyllable" if "+" not in r["tone_code"] else f"disyllable, syllable {r['position']}"
        ),
        axis=1,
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


def plot_ratio_heatmap(ratios, out_path):
    tones = ratios["tone_code"].str.split("+", expand=True)
    table = ratios.assign(tone1=tones[0], tone2=tones[1]).pivot_table(
        index="tone1", columns="tone2", values="ratio_syl1"
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(table, cmap="RdBu_r", vmin=0.35, vmax=0.65)
    ax.set_xticks(range(len(table.columns)), table.columns)
    ax.set_yticks(range(len(table.index)), table.index)
    for i in range(len(table.index)):
        for j in range(len(table.columns)):
            ax.text(j, i, f"{table.iloc[i, j]:.2f}", ha="center", va="center")

    ax.set_xlabel("Tone of syllable 2")
    ax.set_ylabel("Tone of syllable 1")
    ax.set_title("Syllable 1 share of disyllable duration")
    fig.colorbar(im, ax=ax, label="ratio (0.5 = boundry in the middle)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def add_height_slope(df):
    df = df.copy()
    st_cols = [f"st_{i}" for i in range(1, 11)]
    st = df[st_cols].to_numpy()
    df["height_st"] = np.nanmean(st, axis=1)

    dur = (df["end"] - df["start"]).to_numpy()
    x = np.linspace(0, 1, 10)
    slope = [
        np.polyfit(x[~np.isnan(row)], row[~np.isnan(row)], 1)[0]
        if np.sum(~np.isnan(row)) >= 3
        else np.nan
        for row in st
    ]
    df["slope_st_per_s"] = np.array(slope) / dur
    return df


if __name__ == "__main__":
    df = pd.read_csv("data/processed/f0_EMMA_native_nonlex.csv")
    df = add_duration(df)
    df = add_context(df)
    ratios = duration_ratio(df)
    print(df.groupby(["tone", "context"])["dur_ms"].describe().round(0))
    print(ratios.groupby("tone_code")["ratio_syl1"].agg(["mean", "count"]).round(2))
    plot_ratio_heatmap(ratios, "figures/duration_ratio_heatmap.png")
    print("Saved")

    f0 = pd.read_csv("data/processed/f0_EMMA_native_nonlex.csv")
    hs = add_height_slope(f0[f0["usable"]])
    print(
        hs.groupby(["tone_code", "position"])[["height_st", "slope_st_per_s"]]
        .mean()
        .round(1)
        .to_string()
    )
    hs.to_csv("data/processed/height_slope_EMMA_native_nonlex.csv", index=False)
