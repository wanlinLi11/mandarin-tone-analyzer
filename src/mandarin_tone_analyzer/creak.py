import matplotlib.pyplot as plt
import pandas as pd

N_POINTS = 10
CONTEXT_ORDER = ["monosyllable", "disyllable, syllable 1", "disyllable, syllable 2"]


def creak_summary(df):
    df = df.assign(
        context=df.apply(
            lambda r: (
                "monosyllable"
                if "+" not in r["tone_code"]
                else f"disyllable, syllable {r['position']}"
            ),
            axis=1,
        ),
        # unvoiced = no pitch found by Praat (jumps removed by us don't count)
        pct_unvoiced=(df["n_missing"] - df["n_jumps"]) / N_POINTS * 100,
    )

    summary = df.groupby(["tone", "context"])["pct_unvoiced"].mean().unstack()
    return summary[CONTEXT_ORDER]


def plot_creak(summary, out_path):
    fig, ax = plt.subplots(figsize=(8, 4))
    summary.plot.bar(ax=ax, rot=0)
    ax.set_xlabel("Tone")
    ax.set_ylabel("% points without pitch")
    ax.set_title("Unvoiced (likely creaky) points by tone and position")
    ax.legend(title="Position")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


if __name__ == "__main__":
    df = pd.read_csv("data/processed/f0_EMMA_native_nonlex.csv")
    summary = creak_summary(df)
    print(summary.round(1))
    plot_creak(summary, "figures/creak_by_tone.png")
    print("Saved")
