import pandas as pd

from mandarin_tone_analyzer.scoring import add_syllable_label, add_zscore


def test_add_zscore_mean_zero_sd_one():
    df = pd.DataFrame({"st_1": [1.0, 2.0, 3.0], "st_2": [4.0, 5.0, 6.0], "usable": True})
    z = add_zscore(df)[["z_1", "z_2"]].stack()
    assert abs(z.mean()) < 1e-9
    assert abs(z.std() - 1) < 1e-9


def test_add_syllable_label_picks_tone_by_position():
    df = pd.DataFrame(
        {"perceived_tone": ["T1+T4", "T1+T4"], "position": [1, 2], "tone": ["T1", "T2"]}
    )
    out = add_syllable_label(df)
    assert list(out["heard_tone"]) == ["T1", "T4"]
    assert list(out["syllable_correct"]) == [True, False]
