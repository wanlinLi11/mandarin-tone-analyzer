import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import parselmouth

STEP = 0.01  # ProsodyPro F0 sample rate 100 Hz = 10 ms
RELEVANT = {"T2": "valley", "T3": "valley", "T4": "peak"}


def f0_track(pitch, start, end):
    times = pitch.xs()
    f0 = pitch.selected_array["frequency"].astype(float)
    keep = (times >= start) & (times <= end)
    t, y = times[keep], f0[keep]
    y[y == 0] = np.nan  # Praat writes 0 for unvoiced frames
    return t, y


def trim_f0(y, passes=3, maxbump=0.01):
    # ProsodyPro Trimf0: a point sticking out above or below BOTH
    # neighbours is replaced by the line between them (3 passes)

    y = y.copy()
    for _ in range(passes):
        for i in range(1, len(y) - 1):
            left, mid, right = y[i - 1], y[i], y[i + 1]
            spike_up = (mid - left > maxbump and mid > right) or (
                mid - right > maxbump and mid > left
            )
            spike_down = (left - mid > maxbump and right > mid) or (
                right - mid > maxbump and left > mid
            )
            if spike_up or spike_down:
                y[i] = (left + right) / 2

    y[0], y[-1] = y[1], y[-2]  # edge points follow their neighbour
    return y


def smooth_f0(y, width_ms=70, step_ms=10):
    # ProsodyPro: triangular smoothing window, 70ms wide

    half = int(width_ms / step_ms / 2)  # 3 frames each side
    w = np.concatenate([np.arange(1, half + 2), np.arange(half, 0, -1)])
    padded = np.pad(y, half, mode="edge")
    return np.convolve(padded, w / w.sum(), mode="valid")


def turning_point(t, y, find_max, bw=0.02, min_run=3, eps=1e-6):
    # ProsodyPro 5.8.0 TurningPint: Gaussina-weighted quadratic fit, +-20 ms

    i = int(np.argmax(y) if find_max else np.argmin(y))

    # extreme inside a flat run (interpolatd creak/voiceless gap)? -> centre of run
    lo, hi = i, i
    while lo > 0 and abs(y[lo - 1] - y[i]) < eps:
        lo -= 1
    while hi < len(y) - 1 and abs(y[hi + 1] - y[i]) < eps:
        hi += 1
    if hi - lo + 1 >= min_run:
        return (t[lo] + t[hi]) / 2, y[i]

    dt = (t - t[i]) * 1000  # ms, as in Xu Yi's script
    near = np.abs(dt) <= bw * 1000
    w = np.exp(-0.5 * (dt[near] / (bw * 1000)) ** 2)
    a, b, c = np.polyfit(dt[near], y[near], 2, w=np.sqrt(w))

    wrong_shape = (find_max and a >= 0) or (not find_max and a <= 0)
    vertex = -b / (2 * a) if a != 0 else np.inf
    if wrong_shape or abs(vertex) > bw * 1000:  # fallback: the sample itself
        return t[i], y[i]
    return t[i] + vertex / 1000, c - b**2 / (4 * a)


def at_edge(tp_t, start, end, tol=0.015):
    # turning point within 15 ms of the syllable edge = not a real turn
    return (tp_t - start) < tol or (end - tp_t) < tol


def turn_size(t, y, tp_t, tp_f0, find_max):
    # semitones the pitch moves INTO and OUT OF the turning point (within the syllable)

    before, after = y[t <= tp_t], y[t >= tp_t]
    other = np.min if find_max else np.max  # a valley's sides are higher, a peak's lower
    size_in = abs(12 * np.log2(tp_f0 / other(before))) if len(before) else 0.0
    size_out = abs(12 * np.log2(tp_f0 / other(after))) if len(after) else 0.0
    return size_in, size_out


def measure_word(pitch, s1, s2):
    t, y = f0_track(pitch, s1["start"], s2["end"])
    y = pd.Series(y).interpolate(limit_direction="both").to_numpy()
    y_clean = smooth_f0(trim_f0(y))
    boundary = s1["end"]
    rows = []

    for s in (s1, s2):
        name = RELEVANT.get(s["tone"])
        if name is None:  # T1, T5: no turning point
            continue
        find_max = name == "peak"
        m = (t >= s["start"]) & (t <= s["end"])
        tp_t, tp_f0 = turning_point(t[m], y_clean[m], find_max)
        size_in, size_out = turn_size(t[m], y_clean[m], tp_t, tp_f0, find_max)
        rows.append(
            {
                "start": s["start"],  # syllable ID: same value as in the f0 csv
                "tone_code": s1["tone_code"],
                "position": s["position"],
                "tone": s["tone"],
                "type": name,
                "f0": tp_f0,
                "ms_from_boundary": (tp_t - boundary) * 1000,
                "size_in_st": size_in,
                "size_out_st": size_out,
                "edge": at_edge(tp_t, s["start"], s["end"]),
                "loc_ratio": (tp_t - s["start"]) / (s["end"] - s["start"]),
            }
        )
    return rows


def plot_alignment(tp, out="figures/alignment_EMMA_native_nonlex.png"):
    tp = tp.copy()
    tp["label"] = tp["tone_code"] + " syl" + tp["position"].astype(str) + " " + tp["type"]
    labels = sorted(tp["label"].unique(), reverse=True)
    ypos = {lab: i for i, lab in enumerate(labels)}

    fig, ax = plt.subplots(figsize=(8, 0.35 * len(labels) + 1))
    for edge, colour in ((False, "tab:blue"), (True, "lightgrey")):
        d = tp[tp["edge"] == edge]
        ax.scatter(
            d["ms_from_boundary"],
            d["label"].map(ypos),
            color=colour,
            s=20,
            label="edge" if edge else "real turning point",
        )

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("ms from syllable boundary (negative = before)")
    ax.set_title("Turning-point alignment, native reference")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def run_alignment(wav, f0_df):
    """wav + f0 table from run_pitch() -> turning-point table per syllable."""
    # speaker range from this recording (ProsodyPro 5.8.0: 0.58 - 1.85 * median)
    ref_hz = f0_df["ref_hz"].iloc[0]
    floor, ceiling = 0.58 * ref_hz, 1.85 * ref_hz

    sound = parselmouth.Sound(wav)
    pitch = sound.to_pitch_ac(
        time_step=STEP, pitch_floor=floor, pitch_ceiling=ceiling, voicing_threshold=0.3
    )

    di = f0_df[f0_df["tone_code"].str.contains("+", regex=False)].reset_index(drop=True)
    rows = []
    for k in range(0, len(di), 2):
        s1, s2 = di.iloc[k], di.iloc[k + 1]
        assert s1["position"] == 1 and s2["position"] == 2, f"pairing error at row {k}"
        rows += measure_word(pitch, s1, s2)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure F0 turning points per word.")
    parser.add_argument("wav", help="input audio")
    parser.add_argument("f0_csv", help="output of pitch.py")
    parser.add_argument("out", help="output alignment CSV")
    parser.add_argument("--figure", help="optional path for the alignment plot")
    args = parser.parse_args()

    tp = run_alignment(args.wav, pd.read_csv(args.f0_csv))
    tp.to_csv(args.out, index=False)

    summary = (
        tp.groupby(["tone_code", "position", "type"])
        .agg(
            n=("edge", "size"),
            n_edge=("edge", "sum"),
            ms=("ms_from_boundary", "mean"),
            size_in=("size_in_st", "mean"),
            size_out=("size_out_st", "mean"),
        )
        .round(1)
    )
    print(summary.to_string())

    if args.figure:
        plot_alignment(tp, out=args.figure)
