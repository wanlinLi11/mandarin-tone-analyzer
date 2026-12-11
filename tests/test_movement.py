import numpy as np
import pandas as pd
import pytest

from mandarin_tone_analyzer.feedback import movement_sentence
from mandarin_tone_analyzer.scoring import add_t4_fall


def test_t4_fall_from_peak_to_lowest_after():
    row = {
        "start": 0.0,
        "position": 1,
        "tone_code": "T4",
        "tone": "T4",
    }
    row.update({f"f0_{k}": 200.0 for k in range(1, 11)})
    row["f0_9"] = 100.0  # lowest point after the peak
    align = pd.DataFrame(
        [
            {
                "start": 0.0,
                "tone": "T4",
                "type": "peak",
                "f0": 200.0,
                "loc_ratio": 0.2,
            }
        ]
    )
    out = add_t4_fall(pd.DataFrame([row]), align)
    assert out.loc[0, "t4_fall_st"] == pytest.approx(-12.0)  # half the frequency = -12 st


@pytest.mark.parametrize(
    ("rise", "expected"),
    [(0.1, "Let's practise"), (3.0, "Almost there"), (7.0, None), (12.0, None)],
)
def test_t2_rule(rise, expected):
    row = pd.Series(
        {
            "tone": "T2",
            "t2_rise_st": rise,
            "t2_rise_native": 7.7,
        }
    )
    tip = movement_sentence(row)
    if expected is None:
        assert tip is None
    else:
        assert tip.startswith(expected)


def test_t4_small_fall_gets_mild_tip():
    row = pd.Series({"tone": "T4", "t4_fall_st": -1.5, "t4_fall_native": -3.8})
    assert movement_sentence(row).startswith("Almost there")


def test_missing_measure_falls_back_to_shape():
    row = pd.Series({"tone": "T2", "t2_rise_st": np.nan, "t2_rise_native": 7.7, "shape_z": 0.0})
    assert movement_sentence(row) is None  # shape_z 0 = no shape tip


def test_t5_gets_no_pitch_tip():
    row = pd.Series({"tone": "T5", "shape_z": 5.0})  # even a very odd curve
    assert movement_sentence(row) is None
