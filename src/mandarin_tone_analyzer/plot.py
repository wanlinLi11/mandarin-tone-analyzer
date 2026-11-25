import matplotlib.pyplot as plt
import pandas as pd

TONE_COLOURS = {
    "T1": "tab:blue",
    "T2": "tab:orange",
    "T3": "tab:green",
    "T4": "tab:red",
    "T5": "tab:grey"
}


def plot_mean_contours(df, out_path):
    df = df[df["usable"]]   # only reliable syllables
    df = df.assign(context=df.apply(
        lambda r: "monosyllable" if "+" not in r["tone_code"]
        else f"disyllable, syllable {r['position']}", axis = 1
    ))
    print(pd.crosstab(df["context"], df["tone"]))

    cols = [c for c in df.columns if c.startswith("f0_")]
    contexts = ["monosyllable", "disyllable, syllable 1", "disyllable, syllable 2"]

    fig, axes = plt.subplots(1, 3, figsize=(14,4), sharey = True)
    for ax, ctx in zip(axes, contexts):
        sub = df[df["context"]== ctx]
        means = sub.groupby("tone")[cols].mean()
        for tone, row in means.iterrows():
            ax.plot(range(1, len(cols) + 1), row.values, marker="o", label = tone, color = TONE_COLOURS[tone])
            ax.set_title(ctx)
            ax.set_xlabel("Normalized time points")
            ax.set_ylabel("F0 (Hz)")
            ax.legend()

    axes[0].set_ylabel("F0 (Hz)")
    fig.tight_layout()
    fig.savefig(out_path, dpi = 150)


CONTEXT_STYLES = {
    "monosyllable": "-", 
    "disyllable, syllable 1": "--",
    "disyllable, syllable 2": ":"
}

def plot_tone_by_position(df, out_path):
    df = df[df["usable"]]
    df = df.assign(context = df.apply(
        lambda r : "monosyllable" if "+" not in r["tone_code"]
        else f"disyllable, syllable {r['position']}", axis = 1
        ))

    cols = [c for c in df.columns if c.startswith("f0_")]
    tones = ["T1", "T2", "T3", "T4"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey = True)
    for ax, tone in zip(axes, tones):
        sub = df[df["tone"]== tone]
        means = sub.groupby("context")[cols].mean()
        counts = sub["context"].value_counts()
        for ctx, row in means.iterrows():
            ax.plot(range(1, len(cols) + 1), row.values, marker = "o", color = TONE_COLOURS[tone], linestyle = CONTEXT_STYLES[ctx], label = f"{ctx}(n={counts[ctx]})")
            ax.set_title(tone)
            ax.set_xlabel("Normalised time point")
            ax.legend(fontsize = 8)

    axes[0].set_ylabel("F0 (Hz)")
    fig.tight_layout()
    fig.savefig(out_path, dpi = 150)





      

if __name__ == "__main__":
    df = pd.read_csv("data/processed/f0_EMMA_native_nonlex.csv")
    plot_mean_contours(df, "figures/mean_contours_hz.png")
    plot_tone_by_position(df, "figures/tone_by_position_hz.png")
    print("Saved")

    

   