import matplotlib.pyplot as plt
import pandas as pd

TONE_COLOURS = {
    "T1": "tab:blue",
    "T2": "tab:orange",
    "T3": "tab:green",
    "T4": "tab:red",
    "T5": "tab:grey",
}


def plot_mean_contours(df, out_path, prefix="f0_"):
    df = df[df["usable"]]  # only reliable syllables
    df = df.assign(
        context=df.apply(
            lambda r: (
                "monosyllable"
                if "+" not in r["tone_code"]
                else f"disyllable, syllable {r['position']}"
            ),
            axis=1,
        )
    )

    cols = [c for c in df.columns if c.startswith(prefix)]
    contexts = ["monosyllable", "disyllable, syllable 1", "disyllable, syllable 2"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, ctx in zip(axes, contexts):
        sub = df[df["context"] == ctx]
        means = sub.groupby("tone")[cols].mean()
        counts = sub["tone"].value_counts()
        for tone, row in means.iterrows():
            if counts[tone] < 3:  # skip lines based on fewer than 3 syllable
                continue

            ax.plot(
                range(1, len(cols) + 1),
                row.values,
                marker="o",
                label=tone,
                color=TONE_COLOURS[tone],
            )

        ax.set_title(ctx)
        ax.set_xlabel("Normalised time points")
        ax.legend()

    axes[0].set_ylabel("F0 (Hz)" if prefix == "f0_" else "Semitones re. speaker median")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


CONTEXT_STYLES = {
    "monosyllable": "-",
    "disyllable, syllable 1": "--",
    "disyllable, syllable 2": ":",
}


def plot_tone_by_position(df, out_path, prefix="f0_"):
    df = df[df["usable"]]
    df = df.assign(
        context=df.apply(
            lambda r: (
                "monosyllable"
                if "+" not in r["tone_code"]
                else f"disyllable, syllable {r['position']}"
            ),
            axis=1,
        )
    )

    cols = [c for c in df.columns if c.startswith(prefix)]
    tones = ["T1", "T2", "T3", "T4"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    for ax, tone in zip(axes, tones):
        sub = df[df["tone"] == tone]
        means = sub.groupby("context")[cols].mean()
        counts = sub["context"].value_counts()
        for ctx, row in means.iterrows():
            if counts[ctx] < 3:  # skip lines baesd on fewer than 3 syllables
                continue
            ax.plot(
                range(1, len(cols) + 1),
                row.values,
                marker="o",
                color=TONE_COLOURS[tone],
                linestyle=CONTEXT_STYLES[ctx],
                label=f"{ctx}(n={counts[ctx]})",
            )
        ax.set_title(tone)
        ax.set_xlabel("Normalised time point")
        ax.legend(fontsize=8)

    axes[0].set_ylabel("F0 (Hz)" if prefix == "f0_" else "Semitones re. speaker median")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def plot_t5_by_preceding(df, out_path, prefix="f0_"):
    df = df[df["usable"] & (df["tone"] == "T5")]
    df = df.assign(preceding=df["tone_code"].str.split("+").str[0])
    cols = [c for c in df.columns if c.startswith(prefix)]
    means = df.groupby("preceding")[cols].mean()
    counts = df["preceding"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 4))

    x = range(1, len(cols) + 1)
    for _, r in df.iterrows():
        ax.plot(x, r[cols].values, color=TONE_COLOURS[r["preceding"]], alpha=0.3, linewidth=1)
    for prev, row in means.iterrows():
        ax.plot(
            range(1, len(cols) + 1),
            row.values,
            marker="o",
            color=TONE_COLOURS[prev],
            label=f"after {prev} (n={counts[prev]})",
        )

    ax.set_title("Neutral tone (T5) by preceding tone")
    ax.set_xlabel("Normalised time point")
    ax.set_ylabel("F0 (Hz)" if prefix == "f0_" else "Semitones re. speaker median")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


if __name__ == "__main__":
    df = pd.read_csv("data/processed/f0_EMMA_native_nonlex.csv")
    plot_mean_contours(df, "figures/mean_contours_hz.png")
    plot_tone_by_position(df, "figures/tone_by_position_hz.png")
    plot_t5_by_preceding(df, "figures/t5_by_preceding_hz.png")

    plot_mean_contours(df, "figures/mean_contours_st.png", prefix="st_")
    plot_tone_by_position(df, "figures/tone_by_position_st.png", prefix="st_")
    plot_t5_by_preceding(df, "figures/t5_by_preceding_st.png", prefix="st_")

    print("Saved")
