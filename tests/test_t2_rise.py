import numpy as np
import pandas as pd
import pytest

from mandarin_tone_analyzer.scoring import add_t2_rise


def make_f0():
    """
    One T2+T4 word: flat la at 150 Hz, ma with an onset jump (300)
    then a peak (200).
    """
    la = {"start": 0.0, "position": 1, "tone_code": "T2+T4", "tone": "T2"}
    la.update({f"f0_{k}": 150.0 for k in range(1, 11)})

    ma = {"start": 0.3, "position": 2, "tone_code": "T2+T4", "tone": "T4"}
    ma.update({f"f0_{k}": 180.0 for k in range(1, 11)})

    ma["f0_1"] = 300.0  # onset jump: must be ignored
    ma["f0_2"] = 200.0  # true peak
    return pd.DataFrame([la, ma])


def test_t2_rise_uses_next_syllable_and_skips_onset():
    align = pd.DataFrame(
        [
            {
                "start": 0.0,
                "tone": "T2",
                "type": "valley",
                "f0": 150.0,
                "loc_ratio": 0.5,
            }
        ]
    )
    out = add_t2_rise(make_f0(), align)
    expected = 12 * np.log2(200 / 150)
    assert out.loc[0, "t2_rise_st"] == pytest.approx(expected)
    assert np.isnan(out.loc[1, "t2_rise_st"])  # T4 syllable gets no T2 rise


def test_no_valley_gives_nan():
    align = pd.DataFrame(columns=["start", "tone", "type", "f0", "loc_ratio"])
    out = add_t2_rise(make_f0(), align)
    assert out["t2_rise_st"].isna().all()
