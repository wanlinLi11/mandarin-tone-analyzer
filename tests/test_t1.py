import pandas as pd

from mandarin_tone_analyzer.scoring import add_t1_late, add_t1_late_ref
from mandarin_tone_analyzer.feedback import movement_sentence


def make_row(tone, tone_code, position, values):
    row = {
        "tone": tone, 
        "tone_code": tone_code,
        "position": position
    }
    row.update({f"st_{k}": v for k, v in zip(range(1, 11), values)})
    return row



def test_level_t1():
    f0 = pd.DataFrame([make_row("T1", "T1", 1, [2.0]  *10)])
    out = add_t1_late(f0)
    assert out.loc[0, "t1_late_high_st"] == 2.0
    assert out.loc[0, "t1_late_slope_st"] == 0.0


def test_falling_t1():
    values = [2, 2, 2, 2, 2, 2, 1, 0, -1, -2]
    out = add_t1_late(pd.DataFrame([make_row("T1", 'T1', 1, values)]))
    assert out.loc[0, "t1_late_high_st"] == 0.0
    assert out.loc[0, "t1_late_slope_st"] == -4.0


def test_other_tones_get_nan():
    out = add_t1_late(pd.DataFrame([make_row("T4", "T4", 1, [0.0] * 10)]))
    assert pd.isna(out.loc[0, "t1_late_high_st"])
    assert pd.isna(out.loc[0, "t1_late_slope_st"])
    

def test_native_ref_uses_same_combo():
    native = add_t1_late(
        pd.DataFrame(
            [
                make_row("T1", "T1+T3", 1, [3.0] * 10),
                make_row("T1", "T1+T3", 1, [1.0] * 10),
                make_row("T1", "T4+T1", 2, [-5.0] * 10),
            ]
        )
    )
    learner = pd.DataFrame([{"tone_code": "T1+T3", "position": 1}])
    out = add_t1_late_ref(learner, native)
    assert out.loc[0, "t1_high_native"] == 2.0



def t1_row(high, slope, high_native=1.0, slope_native=0.5):
    return {
        "tone": "T1",
        "t1_late_high_st": high,
        "t1_late_slope_st": slope,
        "t1_high_native": high_native,
        "t1_slope_native": slope_native,
    }


def test_t1_like_native_gets_no_tip():
    assert movement_sentence(t1_row(1.0, 0.5)) is None


def test_t1_too_low_gets_tip():
    assert "isn't high enough" in movement_sentence(t1_row(-2.5, 0.5))


def test_t1_falling_gets_tip():
    assert "drops at the end" in movement_sentence(t1_row(1.0, -3.0))



def test_t1_small_difference_gets_no_tip():
    assert movement_sentence(t1_row(-1.0, -1.5)) is None


def test_t1_without_native_gets_no_tip():
    assert movement_sentence(t1_row(-5.0, -5.0, high_native=float("nan"))) is None