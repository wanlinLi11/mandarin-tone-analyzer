import pandas as pd

from mandarin_tone_analyzer.feedback import MOVEMENT_PROBLEM, movement_sentence
from mandarin_tone_analyzer.scoring import add_t3_full_low


def make_f0():
    rows = [
        ("T1+T3", "T1", 1, 0.0),
        ("T1+T3", "T3", 2, -6.0),
        ("T3", "T3", 1, -2.0),
        ("T3+T2", "T3", 1, -5.0),
    ]

    data = []
    for code, tone, pos, low in rows:
        row = {
            "tone_code": code,
            "tone": tone,
            "position": pos,
        }
        row.update({f"st_{k}": 0.0 for k in range(1, 11)})
        row["st_5"] = low
        data.append(row)
    return pd.DataFrame(data)


def test_add_t3_full_low_only_for_second_and_single_t3():
    out = add_t3_full_low(make_f0())
    assert pd.isna(out.loc[0, "t3_full_low_st"])
    assert out.loc[1, "t3_full_low_st"] == -6.0
    assert out.loc[2, "t3_full_low_st"] == -2.0
    assert pd.isna(out.loc[3, "t3_full_low_st"])


def test_shallow_full_t3_gets_go_lower_tip():
    row = {"tone": "T3", "t3_full_low_st": -2.0, "t3_full_low_native": -7.9}
    assert MOVEMENT_PROBLEM["T3"] in movement_sentence(row)


def test_deep_full_t3_gets_go_no_tip():
    row = {"tone": "T3", "t3_full_low_st": -6.0, "t3_full_low_native": -7.9}
    assert movement_sentence(row) is None


def test_unmeasured_t3_gets_no_shape_tip():
    row = {"tone": "T3", "shape_z": 5.0}
    assert movement_sentence(row) is None
