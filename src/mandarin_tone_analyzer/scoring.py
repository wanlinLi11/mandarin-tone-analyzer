import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def add_zscore(df):
    # speaker normalisation (Rose 1987): z = (st - speaker mean) / speaker sd
    st_cols = [c for c in df.columns if c.startswith("st_")]
    values = df.loc[df["usable"], st_cols].stack()
    mean, sd = values.mean(), values.std()
    df = df.copy()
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


if __name__ == "__main__":
    native = add_zscore(pd.read_csv("data/processed/f0_EMMA_native_nonlex.csv"))
    errors = add_zscore(pd.read_csv("data/processed/f0_EMMA_errors_nonlex.csv"))
    ref = build_reference(native)

    missing = set(zip(errors["tone_code"], errors["position"])) - set(ref.index)
    print("No native reference for:", sorted(missing))

    errors = add_labels(errors, "config/stimuli_errors.csv")
    errors = add_syllable_label(errors)
    scored = score_shape(errors[errors["usable"]], ref)
    print(scored.groupby("syllable_correct")["shape_rmse"].describe().round(2))

    ok = scored["shape_rmse"].notna()
    auc = roc_auc_score(~scored.loc[ok, "syllable_correct"], scored.loc[ok, "shape_rmse"])
    print(f"Shape AUC: {auc:.2f}")
