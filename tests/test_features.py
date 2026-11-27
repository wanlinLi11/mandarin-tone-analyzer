import numpy as np 
import pandas as pd
from mandarin_tone_analyzer.features import add_height_slope


def make_syllable(st_values, start=0.0, end=0.2):
    row = {f"st_{i + 1}": v for i, v in enumerate(st_values)}
    row["start"], row["end"] = start, end
    return pd.DataFrame([row])

def test_flat_tone_has_zero_slope():
    df = add_height_slope(make_syllable([2.0] * 10))
    assert df["height_st"].iloc[0] == 2.0 
    assert abs(df["slope_st_per_s"].iloc[0]) < 1e-9

def test_rising_tone_slope():
    # rises 4 st over a 0.2 s syllable -> 20 st/s
    df = add_height_slope(make_syllable(np.linspace(0, 4, 10)))
    assert abs(df["slope_st_per_s"].iloc[0] - 20) < 1e-9

def test_too_few_points_gives_nan():
    values = [1.0, 2.0] + [np.nan] * 8
    df = add_height_slope(make_syllable(values))
    assert np.isnan(df["slope_st_per_s"].iloc[0])


    