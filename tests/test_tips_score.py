from mandarin_tone_analyzer.feedback import (
    CLEAR_LEAD,
    MILD_LEAD,
    sound_points,
    tips_score,
)


def test_no_tip_get_full_points():
    assert sound_points("✅ First sound: Spot on!") == 100


def test_mild_tip():
    assert sound_points(f"🎯 First sound: {MILD_LEAD} Your voice ...") == 60


def test_clear_tip():
    assert sound_points(f"🎯 Second sound: {CLEAR_LEAD} Your voice ...") == 20


def test_not_heard_is_left_out():
    assert sound_points("🎧 First sound: I couldn't hear this one clearly.") is None


def test_word_with_no_heard_sound_has_no_score():
    rows = [
        {
            "position": 1,
            "usable": False,
        },
        {
            "position": 2,
            "usable": False,
        },
    ]
    assert tips_score(rows) is None
