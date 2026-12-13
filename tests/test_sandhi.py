import pandas as pd

from mandarin_tone_analyzer.feedback import SANDHI_PROBLEM, movement_sentence
from mandarin_tone_analyzer.scoring import is_sandhi_t3


def test_is_sandhi_t3_only_for_first_of_t3_t3():
    f0 = pd.DataFrame(
        {
            "tone": ["T3", "T3", "T3", "T1"],
            "position": [1, 2, 1, 2],
        }
    )
    assert is_sandhi_t3(f0, 0)
    assert not is_sandhi_t3(f0, 1)
    assert not is_sandhi_t3(f0, 2)


def test_flat_sandhi_t3_gets_sandhi_tip():
    row = {
        "tone": "T3",
        "t2_rise_st": 0.5,
        "t2_rise_native": 4.0,
    }
    assert SANDHI_PROBLEM in movement_sentence(row)


def test_good_sandhi_t3_gets_no_tip():
    row = {
        "tone": "T3",
        "t2_rise_st": 4.5,
        "t2_rise_native": 4.0,
    }
    assert movement_sentence(row) is None


def test_non_sandhi_t3_never_gets_sandhi_tip():
    row = {
        "tone": "T3",
        "t2_rise_st": float("nan"),
        "shape_z": 0.0,
    }
    result = movement_sentence(row)
    assert result is None or SANDHI_PROBLEM not in result
