import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def add_zscore(df, baseline=None):
    """Speaker normalisation (Rose 1987): z = (st - speaker mean) / speaker sd.

    baseline: f0 table of a longer recording of the same speaker.
    If given, semitones, mean and sd come from it, so a single word is scaled by
    the speaker's whole range, not by itself (own choice).
    """
    st_cols = [c for c in df.columns if c.startswith("st_")]
    df = df.copy()
    if baseline is not None:
        ref_hz = baseline["ref_hz"].iloc[0]
        for c in st_cols:
            df[c] = 12 * np.log2(df[c.replace("st_", "f0_")] / ref_hz)
        source = baseline
    else:
        source = df
    values = source.loc[source["usable"], st_cols].stack()
    mean, sd = values.mean(), values.std()
    for c in st_cols:
        df[c.replace("st_", "z_")] = (df[c] - mean) / sd
    return df


def build_reference(native):
    # mean and sd of each z-point, per tone combination and syllable position
    z_cols = [c for c in native.columns if c.startswith("z_")]
    usable = native[native["usable"]]
    return usable.groupby(["tone_code", "position"])[z_cols].agg(["mean", "std"])


def score_shape(learner, ref):
    # RMSE between learner z-contour and native mean contour (same tone_code + position)

    z_cols = [c for c in learner.columns if c.startswith("z_")]
    means = ref.xs("mean", axis=1, level=1)  # keep only the mean columns
    keys = list(zip(learner["tone_code"], learner["position"]))
    target = means.reindex(keys).to_numpy()  # NaN where no reference
    diff = learner[z_cols].to_numpy() - target
    out = learner.copy()
    out["has_ref"] = [k in means.index for k in keys]
    out["shape_rmse"] = np.sqrt(np.nanmean(diff**2, axis=1))
    return out


def add_shape_z(learner, native_scored):
    """Shape distance as z: compared with native tokens' own distances
    (pooled, own choice.)"""
    nat = native_scored[native_scored["usable"]]
    out = learner.copy()
    out["shape_z"] = (out["shape_rmse"] - nat["shape_rmse"].mean()) / nat["shape_rmse"].std()
    return out


def score_duration(learner, native):
    # duration relative to the speaker's own average (speaking-rate normalisation)
    # compared with native for the same tone_code + position.
    # Own choice: one pooled within-group std instead of a std per group, because
    # each native group has only ~4 tokens and per-group stds were unstable.
    def rel_log_dur(df):
        log_dur = np.log(df["end"] - df["start"])
        return log_dur - log_dur.mean()  # remove this recording's overall tempo

    nat = native.assign(rel=rel_log_dur(native))
    groups = nat.groupby(["tone_code", "position"])["rel"]
    resid = nat["rel"] - groups.transform("mean")
    pooled_std = np.sqrt((resid**2).sum() / (len(nat) - groups.ngroups))

    keys = list(zip(learner["tone_code"], learner["position"]))
    ref_mean = groups.mean().reindex(keys).to_numpy()
    out = learner.copy()
    out["dur_ms"] = (out["end"] - out["start"]) * 1000
    out["dur_z"] = (rel_log_dur(out).to_numpy() - ref_mean) / pooled_std
    return out


def score_timing(learner, learner_align, native_align):
    # where the peak/valley sits in the syllable (loc_ratio, 0-1),
    # compare with native for same tone_code + position
    # Own choice: pooled within-group std (as in score_duration), because each
    # native group has only ~4 tokens.

    nat = native_align.dropna(subset=["loc_ratio"])
    groups = nat.groupby(["tone_code", "position"])["loc_ratio"]
    resid = nat["loc_ratio"] - groups.transform("mean")
    pooled_std = np.sqrt((resid**2).sum() / (len(nat) - groups.ngroups))

    align = learner_align[["start", "loc_ratio"]].copy()
    align["key"] = align["start"].round(4)
    out = learner.copy()
    out["key"] = out["start"].round(4)
    out = out.merge(align[["key", "loc_ratio"]], on="key", how="left").drop(columns="key")
    keys = list(zip(out["tone_code"], out["position"]))
    ref_mean = groups.mean().reindex(keys).to_numpy()
    out["timing_z"] = (out["loc_ratio"].to_numpy() - ref_mean) / pooled_std
    return out


def add_labels(f0, stimuli_csv):
    # attach the perceptual labels (one per token) to each syllable row, by order
    labels = pd.read_csv(stimuli_csv)
    f0 = f0.copy()
    f0["token"] = (f0["position"] == 1).cumsum() - 1  # 0, 0, 1, 2, 2, ...
    return f0.join(labels[["trial", "perceived_tone", "error_type"]], on="token")


def add_syllable_label(df):
    # tone heard on THIS syllable, from perceived_tone (e.g. "T1+T5", position 1 -> "T1")
    df = df.copy()
    heard = df["perceived_tone"].str.strip().str.split("+")
    pos = df["position"] - 1
    df["heard_tone"] = [h[i] if i < len(h) else None for h, i in zip(heard, pos)]
    df["syllable_correct"] = df["heard_tone"] == df["tone"]
    return df


def hubert_pipeline(hubert_cols, extra_cols):
    # PCA only on the HuBERT columns; extra columns (target tone) pass through unchanged
    prep = ColumnTransformer(
        [
            (
                "hubert",
                make_pipeline(StandardScaler(), PCA(n_components=20, random_state=0)),
                hubert_cols,
            ),
            ("extra", "passthrough", extra_cols),
        ]
    )
    return make_pipeline(prep, LogisticRegression(max_iter=1000))


def acoustic_features(scored):
    """ "Build the model's input table (same for training and scoring)"""
    return pd.DataFrame(
        {
            "shape": scored["shape_rmse"],
            "dur": scored["dur_z"],
            "timing": scored["timing_z"].abs(),
        }
    )


def load_model(path):
    """Load a model saved with --save-model"""
    return joblib.load(path)


def predict_error_prob(bundle, scored):
    """Return, per sound, the probability that a listener would hear it was wrong"""
    X = acoustic_features(scored)[bundle["features"]]
    return bundle["model"].predict_proba(X)[:, 1]


def is_sandhi_t3(f0, i):
    """
    True if row i is the first syllable of a T3+T3 word.
    In T3+T3 the first T3 is said with a rise like T2 (third-tone sandhi, Xu, 1997).
    Our native data agrees: valley -4.1 st at 0.54 like T2.
    """
    if f0.loc[i, "tone"] != "T3" or f0.loc[i, "position"] != 1:
        return False
    if i + 1 >= len(f0):
        return False
    nxt = f0.loc[i + 1]
    return nxt["position"] == 2 and nxt["tone"] == "T3"


def add_t2_rise(f0, align):
    """
    Rise from the T2 valley to the higest f0 after it, in semitones(own choice).

    Also measured for the first T3 of a T3+T3 word, because sandhi
    makes it rise like T2 (Xu, 1997).

    Search window: the rest of tye syllable after the valley, plus points 2-5
    of the next syllable in the same word, because the T2 peak is often delyed into
    the next syllable (Xu, 2001, F0 peak delay). Point 1 of the next syllable is
    skipped because of onset jumps.
    """
    f0 = f0.reset_index(drop=True).copy()
    f0["t2_rise_st"] = np.nan
    is_t2_or_t3 = (align["tone"] == "T2") | (align["tone"] == "T3")
    valleys = align[is_t2_or_t3 & (align["type"] == "valley")]
    for _, v in valleys.iterrows():
        i = (f0["start"] - v["start"]).abs().idxmin()
        if v["tone"] == "T3" and not is_sandhi_t3(f0, i):
            continue
        row = f0.loc[i]
        first = int(v["loc_ratio"] * 10) + 1
        after = [row[f"f0_{k}"] for k in range(first, 11)]
        if row["position"] == 1 and i + 1 < len(f0) and f0.loc[i + 1, "position"] == 2:
            after += [f0.loc[i + 1, f"f0_{k}"] for k in range(2, 6)]
        after = np.array(after, dtype=float)
        if np.isnan(after).all():
            continue
        f0.loc[i, "t2_rise_st"] = 12 * np.log2(np.nanmax(after) / v["f0"])
    return f0


def add_t2_rise_ref(df, native_rise):
    """
    Add the native mean T2 rise for the same tone combination and position (own choice).
    """
    ref = (
        native_rise.groupby(["tone_code", "position"])["t2_rise_st"]
        .mean()
        .rename("t2_rise_native")
        .reset_index()
    )
    return df.merge(ref, on=["tone_code", "position"], how="left")


def add_t2_low(f0, align):
    """
    How low the T2 valley goes (t2_low_st, st re ref_hz) and where it is in
    the syllable (t2_turn = loc_ratio, 0 = start, 1 = end).

    A deeper and later turning point makes a rise sound like T3 (Shen & Lin, 1991;
    Moore & Jongman, 1997). How we measure it is our own choice. Single-syllable
    T2 has no valley in the alignment, so it stays NaN.
    """
    f0 = f0.reset_index(drop=True).copy()
    f0["t2_low_st"] = np.nan
    f0["t2_turn"] = np.nan
    valleys = align[(align["tone"] == "T2") & (align["type"] == "valley")]
    for _, v in valleys.iterrows():
        i = (f0["start"] - v["start"]).abs().idxmin()
        f0.loc[i, "t2_low_st"] = 12 * np.log2(v["f0"] / f0.loc[i, "ref_hz"])
        f0.loc[i, "t2_turn"] = v["loc_ratio"]
    return f0


def add_t2_low_ref(df, native_low):
    """
    Add native T2 lines per position (own choice).

    Too deep and too late (sounds like T3), native middle half:
    t2_low_line = 25th percentile of native valley,
    t2_turn_line = 75th percentile of native turning point.

    Too high and too early, no real dip (sounds like T1), native
    middile 80%:
    t2_high_line = 90th percentile of native valley high,
    t2_early_line = 10th percentile of native turning point.

    Per position, not per combination: about 4 native tokens per combination
    are too few for a percentile.
    """
    t2 = native_low[native_low["tone"] == "T2"]
    ref = t2.groupby("position").agg(
        t2_low_line=("t2_low_st", lambda s: s.quantile(0.25)),
        t2_turn_line=("t2_turn", lambda s: s.quantile(0.75)),
        t2_high_line=("t2_low_st", lambda s: s.quantile(0.9)),
        t2_early_line=("t2_turn", lambda s: s.quantile(0.1)),
    )
    ref = ref.reset_index()
    return df.merge(ref, on="position", how="left")


def is_half_t3(f0, i):
    """
    True if row i is a first-syllable T3 before T1, T2, T4, or T5.

    This "half T3" is low without the final rise (Xu, 1997).
    T3 before T3 is sandhi instead (see is_sandhi_t3).
    """
    if f0.loc[i, "tone"] != "T3" or f0.loc[i, "position"] != 1:
        return False
    if i + 1 >= len(f0):
        return False
    nxt = f0.loc[i + 1]
    return nxt["position"] == 2 and nxt["tone"] != "T3"


def add_t3_low(f0, align):
    """
    How low the half-T3 valley goes, in semitones relative to the
    speaker's reference pitch ref_hz (own choice).
    Negative = below the reference.

    A low target is the main cue of T3, and extra-low f0 helps listeners
    hear T3 (Huang, 2020). The rise after the valley is not used.
    """
    f0 = f0.reset_index(drop=True).copy()
    f0["t3_low_st"] = np.nan
    valleys = align[(align["tone"] == "T3") & (align["type"] == "valley")]
    for _, v in valleys.iterrows():
        i = (f0["start"] - v["start"]).abs().idxmin()
        if not is_half_t3(f0, i):
            continue
        f0.loc[i, "t3_low_st"] = 12 * np.log2(v["f0"] / f0.loc[i, "ref_hz"])
    return f0


def add_t3_low_ref(df, native_low):
    """ "
    Add the native mean half-T3 low for the same tone combination and
    position (own choice).
    """
    ref = (
        native_low.groupby(["tone_code", "position"])["t3_low_st"]
        .mean()
        .rename("t3_low_native")
        .reset_index()
    )
    return df.merge(ref, on=["tone_code", "position"], how="left")


T3_FULL_NATIVE_LOW_ST = -7.9


def add_t3_full_low(f0):
    """
    How low a full T3 goes: the lowest of the 10 points,
    in st re ref_hz (own choice).

    Full T3 = second syllable or single syllable. Depth is the main cue
    bewteen T2 and T3 (Shen & Lin 1991, Moore & Jongman 1997). Turning point
    and the rise at the end did not separate correct T3 from T2-like T3 in our data.
    So they are not used.
    """
    f0 = f0.reset_index(drop=True).copy()
    cols = [f"st_{k}" for k in range(1, 11)]
    mono = ~f0["tone_code"].str.contains("+", regex=False)
    full = (f0["tone"] == "T3") & ((f0["position"] == 2) | mono)
    f0["t3_full_low_st"] = np.nan
    f0.loc[full, "t3_full_low_st"] = f0.loc[full, cols].min(axis=1)
    f0["t3_full_low_native"] = np.where(full, T3_FULL_NATIVE_LOW_ST, np.nan)
    return f0


T1_LATE_POINTS = [f"st_{k}" for k in range(6, 11)]


def add_t1_late(f0):
    """
    Late height and late slope of T1, in st re ref_hz.

    t1_late_high_st = mean of points 6-10, because the tone target is
    reached late in the syllable (Xu & Wang, 2001).
    t1_late_slope_st = point 10 minus point 6; negative = falling (own choice).
    Other tones get NaN.
    """
    f0 = f0.reset_index(drop=True).copy()
    t1 = f0["tone"] == "T1"
    f0["t1_late_high_st"] = np.nan
    f0["t1_late_slope_st"] = np.nan
    f0.loc[t1, "t1_late_high_st"] = f0.loc[t1, T1_LATE_POINTS].mean(axis=1)
    f0.loc[t1, "t1_late_slope_st"] = f0.loc[t1, "st_10"] - f0.loc[t1, "st_6"]
    return f0


T1_LATE_COLS = ["t1_late_high_st", "t1_late_slope_st"]


def add_t1_late_ref(df, native):
    """
    Add the native mean T1 late height and slope for the same tone combination and
    position (own choice). T1 height depends on its neighbours:
    raised before a low tone, lowered after a fall (Xu, 1997).
    """
    ref = native.groupby(["tone_code", "position"])[T1_LATE_COLS].mean()
    ref = ref.rename(
        columns={
            "t1_late_high_st": "t1_high_native",
            "t1_late_slope_st": "t1_slope_native",
        }
    )
    ref = ref.reset_index()
    return df.merge(ref, on=["tone_code", "position"], how="left")


def add_t4_fall(f0, align):
    """
    Fall from the T4 peak to the lowest f0 after it in the same syllable,
    in semitones (own choice, mirroring add_t2_rise).
    Negative = falling.
    """
    f0 = f0.reset_index(drop=True).copy()
    f0["t4_fall_st"] = np.nan
    peaks = align[(align["tone"] == "T4") & (align["type"] == "peak")]
    for _, p in peaks.iterrows():
        i = (f0["start"] - p["start"]).abs().idxmin()
        row = f0.loc[i]
        first = int(p["loc_ratio"] * 10) + 1
        after = np.array([row[f"f0_{k}"] for k in range(first, 11)], dtype=float)
        if np.isnan(after).all():
            continue
        f0.loc[i, "t4_fall_st"] = 12 * np.log2(np.nanmin(after) / p["f0"])
    return f0


def add_t4_fall_ref(df, native_fall):
    """
    Add the native mean T4 fall for the same tone combination and position
    (own choice).
    """
    ref = (
        native_fall.groupby(["tone_code", "position"])["t4_fall_st"]
        .mean()
        .rename("t4_fall_native")
        .reset_index()
    )
    return df.merge(ref, on=["tone_code", "position"], how="left")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Score learner syllables against a native reference"
    )
    parser.add_argument("native_f0", help="f0 CSV of the native reference (pitch.py)")
    parser.add_argument("learner_f0", help="f0 CSV of the learner recording (pitch.py)")
    parser.add_argument("labels", help="stimulus CSV with perceived_tone labels.")
    parser.add_argument("native_align", help="alignment CSV of the native reference")
    parser.add_argument("learner_align", help="alignment CSV of the learner recording")
    parser.add_argument("--hubert", help="optional HuBERT embeddings CSV (embeddings.py)")
    parser.add_argument("--save-model", help="optional path to save the trained model (.joblib)")
    args = parser.parse_args()

    native = add_zscore(pd.read_csv(args.native_f0))
    errors = add_zscore(pd.read_csv(args.learner_f0))
    ref = build_reference(native)

    missing = set(zip(errors["tone_code"], errors["position"])) - set(ref.index)
    print("No native reference for:", sorted(missing))

    errors = add_labels(errors, args.labels)
    errors = add_syllable_label(errors)
    errors = score_duration(errors, native)
    errors = score_timing(
        errors,
        pd.read_csv(args.learner_align),
        pd.read_csv(args.native_align),
    )
    scored = score_shape(errors[errors["usable"]], ref)

    print(scored.groupby("syllable_correct")["shape_rmse"].describe().round(2))
    print(scored.groupby("syllable_correct")["dur_z"].describe().round(2))

    ok = scored["dur_z"].notna()
    auc = roc_auc_score(~scored.loc[ok, "syllable_correct"], scored.loc[ok, "dur_z"].abs())
    print(f"Duration AUC: {auc:.2f}")

    ok = scored["shape_rmse"].notna()
    auc = roc_auc_score(~scored.loc[ok, "syllable_correct"], scored.loc[ok, "shape_rmse"])
    print(f"Shape AUC: {auc:.2f}")

    ok = scored["timing_z"].notna()
    print("Timing n:", ok.sum())
    auc = roc_auc_score(~scored.loc[ok, "syllable_correct"], scored.loc[ok, "timing_z"].abs())
    print(f"Timing AUC: {auc:.2f}")

    X = acoustic_features(scored)

    y = ~scored["syllable_correct"]  # 1 = heard as wrong
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(),
    )

    cv = GroupKFold(n_splits=5)
    prob = cross_val_predict(model, X, y, groups=scored["token"], cv=cv, method="predict_proba")[
        :, 1
    ]
    print(f"Combined AUC (5-fold, grouped by word): {roc_auc_score(y, prob):.2f}")

    model.fit(X, y)
    if args.save_model:
        joblib.dump({"model": model, "features": list(X.columns)}, args.save_model)
        print(f"Model saved to {args.save_model}")
    names = model[:-1].get_feature_names_out(X.columns)
    coefs = model[-1].coef_[0]
    print(pd.Series(coefs, index=names).round(2).sort_values())

    # baseline: knows only WHICH tone/position was intended, no acoustics
    X_tone = pd.get_dummies(scored["tone"] + "_" + scored["position"].astype(str))
    prob_tone = cross_val_predict(
        LogisticRegression(), X_tone, y, groups=scored["token"], cv=cv, method="predict_proba"
    )[:, 1]
    print(f"Target-tone-only AUC: {roc_auc_score(y, prob_tone):.2f}")

    # acoustics on top of the target tone
    X_both = pd.concat([X_tone, X], axis=1)
    prob_both = cross_val_predict(
        model, X_both, y, groups=scored["token"], cv=cv, method="predict_proba"
    )[:, 1]
    print(f"Target-tone + acoustics AUC: {roc_auc_score(y, prob_both):.2f}")

    # HuBERT embeddings for the same syllable, joined on the start-time ID
    if args.hubert:
        hub = pd.read_csv(args.hubert)
        hub["key"] = hub["start"].round(4)
        keys = pd.DataFrame({"key": scored["start"].round(4)})
        H = keys.merge(hub.drop(columns="start"), on="key", how="left").drop(columns="key")
        H.index = scored.index  # line up with other feature tables

        for label, feats, extra in [
            ("HuBERT only", H, []),
            ("Target tone + HuBERT", pd.concat([H, X_tone], axis=1), list(X_tone.columns)),
        ]:
            model_h = hubert_pipeline(list(H.columns), extra)
            p = cross_val_predict(
                model_h, feats, y, groups=scored["token"], cv=cv, method="predict_proba"
            )[:, 1]
            print(f"{label} AUC: {roc_auc_score(y, p):.2f}")
