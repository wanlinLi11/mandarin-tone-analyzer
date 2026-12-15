import pandas as pd
import pytest

from mandarin_tone_analyzer.feedback import movement_sentence
from mandarin_tone_analyzer.scoring import add_t2_low, add_t2_low_ref


def test_t2_low_and_turn():
    f0 = pd.DataFrame([{"tone": "t2", "position": 1, "start": 0.0, "ref_hz": 200.0}])
    align = pd.DataFrame(
        [{"tone": "T2", "type": "valley", "start": 0.0, "f0": 100.0, "loc_ratio": 0.4}]
    )
    out = add_t2_low(f0, align)
    # 100 Hz is one octave below 200 Hz = -12 st
    assert out.loc[0, "t2_low_st"] == -12.0
    assert out.loc[0, "t2_turn"] == 0.4


def test_t3_valley_is_ignored():
    f0 = pd.DataFrame(
        [
            {
                "tone": "T3",
                "position": 2,
                "start": 0.0,
                "ref_hz": 200.0,
            }
        ]
    )
    align = pd.DataFrame(
        [
            {
                "tone": "T3",
                "type": "valley",
                "start": 0.0,
                "f0": 100.0,
                "loc_ratio": 0.9,
            }
        ]
    )
    out = add_t2_low(f0, align)
    assert pd.isna(out.loc[0, "t2_low_st"])


def test_native_lines_per_position():
    native = pd.DataFrame(
        {
            "tone": ["T2"] * 4,
            "position": [1] * 4,
            "t2_low_st": [-5.0, -4.0, -3.0, -2.0],
            "t2_turn": [0.2, 0.4, 0.6, 0.8],
        }
    )
    out = add_t2_low_ref(pd.DataFrame({"position": [1]}), native)
    assert out.loc[0, "t2_low_line"] == pytest.approx(-4.25)
    assert out.loc[0, "t2_turn_line"] == pytest.approx(0.65)
    assert out.loc[0, "t2_high_line"] == pytest.approx(-2.3)
    assert out.loc[0, "t2_early_line"] == pytest.approx(0.26)


def t2_row(low, turn, rise=6.0):
    return {
        "tone": "T2",
        "t2_rise_st": rise,
        "t2_rise_native": 5.0,
        "t2_low_st": low,
        "t2_turn": turn,
        "t2_low_line": -4.2,
        "t2_turn_line": 0.57,
        "t2_high_line": -2.9,
        "t2_early_line": 0.34,
    }


def test_high_and_early_valley_gets_flat_tip():
    assert "stays high from the start" in movement_sentence(t2_row(-1.0, 0.05))


def test_high_but_late_valley_gets_no_tip():
    assert movement_sentence(t2_row(-1.0, 0.5)) is None


def test_deep_and_late_dip_gets_tip():
    assert "dips down too low" in movement_sentence(t2_row(-6.0, 0.7))


def test_deep_but_early_dip_gets_no_tip():
    assert movement_sentence(t2_row(-6.0, 0.3)) is None


def test_small_rise_still_gets_rise_tip():
    text = movement_sentence(t2_row(-6.0, 0.7, rise=0.5))
    assert "doesn't go up enough" in text
