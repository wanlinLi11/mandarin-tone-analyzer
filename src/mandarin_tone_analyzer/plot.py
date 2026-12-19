import matplotlib.pyplot as plt
import numpy as np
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


def word_curve(rows, cols):
    """
    Join a word's syllable in order inot one curve, e.g. 10 + 10 = 20 points.
    """
    return rows.sort_values("position")[cols].to_numpy().ravel()


def centred_curves(learner_f0, native_f0, tone_code, prefix="st_"):
    """
    Learner curve, native mean and native SD for one word, each centred.

    Own choice: each curve is centred on its own mean, so a higher or lower voices
    does not count; only shape and size of movement do. Used by the picture and by the
    shape part of the score, so the two always agree.

    If no usable native syllable exists for a position, that part is NaN.
    """
    cols = [c for c in native_f0.columns if c.startswith(prefix)]
    you = learner_f0[learner_f0["tone_code"] == tone_code]
    native = native_f0[(native_f0["tone_code"] == tone_code) & native_f0["usable"]]
    by_position = native.groupby("position")[cols]
    positions = sorted(you["position"])

    learner = word_curve(you, cols)
    native_mean = by_position.mean().reindex(positions).to_numpy().ravel()
    native_sd = by_position.std().reindex(positions).to_numpy().ravel()
    learner = learner - np.nanmean(learner)
    native_mean = native_mean - np.nanmean(native_mean)
    return learner, native_mean, native_sd


def plot_learner_vs_native(
    learner_f0, native_f0, tone_code, word, out_path, practise=(), prefix="st_"
):
    """
    Draw the learner's word over the native average for the same word.

    practise: positions of syllables that got a tip (1 = first, 2 = second);
    these are shaded so the learner sees which part to work on.
    """
    cols = [c for c in native_f0.columns if c.startswith(prefix)]
    you = learner_f0[learner_f0["tone_code"] == tone_code].sort_values("position")
    learner, native_mean, native_sd = centred_curves(learner_f0, native_f0, tone_code, prefix)

    n_points = len(cols)
    syllables = you["syllable"].tolist()
    x = np.arange(1, len(learner) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for i, position in enumerate(you["position"]):
        if position in practise:
            ax.axvspan(
                i * n_points + 0.5,
                (i + 1) * n_points + 0.5,
                color="tab:red",
                alpha=0.12,
                label="practise this sound",
            )

    ax.fill_between(
        x,
        native_mean - native_sd,
        native_mean + native_sd,
        color="tab:grey",
        alpha=0.25,
        label="usual range of the model voice",
    )
    ax.plot(x, native_mean, color="tab:grey", marker="o", label="model voice")
    ax.plot(x, learner, color="tab:orange", marker="o", linewidth=2.5, label="your voice")
    for i in range(1, len(syllables)):
        ax.axvline(i * n_points + 0.5, color="black", linestyle=":", linewidth=1)
    ax.set_xticks([i * n_points + (n_points + 1) / 2 for i in range(len(syllables))])
    ax.set_xticklabels(syllables, fontsize=12)
    ax.set_xlabel("time →")
    ax.set_ylabel("lower ← voice pitch → higher")
    ax.set_yticks([])

    ax.set_title(f"{word}: how your voice moves, compared with the model voice")
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv("data/processed/f0_EMMA_native_nonlex.csv")
    plot_mean_contours(df, "figures/mean_contours_hz.png")
    plot_tone_by_position(df, "figures/tone_by_position_hz.png")
    plot_t5_by_preceding(df, "figures/t5_by_preceding_hz.png")

    plot_mean_contours(df, "figures/mean_contours_st.png", prefix="st_")
    plot_tone_by_position(df, "figures/tone_by_position_st.png", prefix="st_")
    plot_t5_by_preceding(df, "figures/t5_by_preceding_st.png", prefix="st_")

    print("Saved")
