import math

from mandarin_tone_analyzer.feedback import describe_z, sentence_for


def test_describe_z_levels():
    assert describe_z(0.4) == "ok"
    assert describe_z(-1.5) == "mild"
    assert describe_z(2.7) == "clear"


def test_describe_z_missing():
    assert describe_z(None) is None
    assert describe_z(math.nan) is None


def test_sentence_for_direction_and_strength():
    assert sentence_for("dur_z", 1.5).startswith("Almost there! You're holding")
    assert sentence_for("timing_z", -2.4, tone="T4").startswith(
        "Let's practise this one: Your voice drops"
    )
    assert sentence_for("timing_z", -2.4, tone="T1") is None
    assert sentence_for("dur_z", 0.3) is None
