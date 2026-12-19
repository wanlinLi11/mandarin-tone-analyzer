import numpy as np
import pandas as pd
import pytest

from mandarin_tone_analyzer.score import curve_distance, shape_points, word_score

COLS = [f"st_{i}" for i in range(1, 11)]
SHAPE = np.linspace(-2, 2, 10)  # a simple rising curve


def make_word(values):
    """
    Fake one-syllable word: one row of the pitch table.
    """
    row = {
        "tone_code": "T2",
        "position": 1,
        "usable": True,
    }
    row.update(dict(zip(COLS, values)))
    return pd.DataFrame([row])


def test_same_shape_height_higher_voice_has_no_distance():
    native = pd.concat([make_word(SHAPE), make_word(SHAPE)])
    assert curve_distance(make_word(SHAPE + 5), native, "T2") == pytest.approx(0)


def test_opposite_shape_is_far():
    native = pd.concat([make_word(SHAPE), make_word(SHAPE)])
    assert curve_distance(make_word(-SHAPE), native, "T2") > 2


def test_shape_points_scale():
    assert shape_points(1.0) == 100
    assert shape_points(2.9) == pytest.approx(50)
    assert shape_points(4.4) == 0
    assert shape_points(9.0) == 0
    assert shape_points(float("nan")) is None


def test_word_score_combines_parts():
    assert word_score(80, 50) == 74
    assert word_score(None, 50) == 50
    assert word_score(80, None) == 80
    assert word_score(None, None) is None


def test_missing_native_syllable_gives_no_distance():
    learner = pd.concat([make_word(SHAPE), make_word(SHAPE)])
    learner["tone_code"] = "T1+T3"
    learner["position"] = [1, 2]
    native = learner.copy()
    native["usable"] = [True, False]
    assert np.isnan(curve_distance(learner, native, "T1+T3"))
