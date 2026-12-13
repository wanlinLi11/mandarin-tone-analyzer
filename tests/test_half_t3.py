import pandas as pd

from mandarin_tone_analyzer.feedback import MOVEMENT_PROBLEM, movement_sentence
from mandarin_tone_analyzer.scoring import add_t3_low, is_half_t3


def test_is_half_t3_only_for_first_t3_before_other_tone():
    f0 = pd.DataFrame(
        {"tone": ["T3", "T2", "T3", "T3", "T2", "T3"], "position": [1, 2, 1, 2, 1, 2]}
    )
    assert is_half_t3(f0, 0)
    assert not is_half_t3(f0, 2)
    assert not is_half_t3(f0, 5)


def test_add_t3_low_measures_valley_below_reference():
    f0 = pd.DataFrame(
        {
            "tone": ["T3", "T1"],
            "position": [1, 2],
            "start": [0.0, 0.3],
            "ref_hz": [200.0, 200.0],
        }
    )
    align = pd.DataFrame({"tone": ["T3"], "type": ["valley"], "start": [0.0], "f0": [100.0]})
    out = add_t3_low(f0, align)
    assert round(out.loc[0, "t3_low_st"], 1) == -12.0
    assert pd.isna(out.loc[1, "t3_low_st"])


def test_shallow_half_t3_gets_lower_tip():
    row = {
        "tone": "T3",
        "t3_low_st": -0.5,
        "t3_low_native": -6.6,
    }
    assert MOVEMENT_PROBLEM["T3"] in movement_sentence(row)


def test_deep_half_t3_gets_no_tip():
    row = {
        "tone": "T3",
        "t3_low_st": -7.0,
        "t3_low_native": -6.6,
    }
    assert movement_sentence(row) is None
