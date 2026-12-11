import math

from mandarin_tone_analyzer.feedback import (
    describe_z,
    feedback_for_sound,
    feedback_for_word,
    sentence_for,
)


def test_describe_z_levels():
    assert describe_z(0.4) == "ok"
    assert describe_z(-1.5) == "mild"
    assert describe_z(2.7) == "clear"


def test_describe_z_missing():
    assert describe_z(None) is None
    assert describe_z(math.nan) is None


def test_sentence_for_direction_and_strength():
    # length tips only for a too-long T5, always mild
    assert sentence_for("dur_z", 1.5, tone="T5").startswith("Almost there! You're holding")
    assert sentence_for("dur_z", 2.5, tone="T5").startswith("Almost there!")
    assert sentence_for("timing_z", 1.5, tone="T1") is None
    assert sentence_for("timing_z", -2.5, tone="T5") is None
    assert sentence_for("dur_z", 0.3, tone="T5") is None
    # timing tips unchanged
    assert sentence_for("timing_z", 2.4, tone="T4").startswith(
        "Let's practise this one: Your voice drops"
    )
    assert sentence_for("timing_z", -2.4, tone="T1") is None


def test_feedback_for_sound_praise_and_tip():
    good = {"position": 1, "dur_z": 0.2, "timing_z": None, "tone": "T1", "start": 1.0}
    off = {"position": 2, "dur_z": 0.4, "timing_z": -2.3, "tone": "T4", "start": 1.3}
    assert feedback_for_sound(good).startswith("✅ First sound:")
    assert feedback_for_sound(off).startswith("🎯 Second sound:")


def test_feedback_for_word_summary():
    good = {"position": 1, "dur_z": 0.2, "timing_z": None, "tone": "T1", "start": 1.0}
    off = {"position": 2, "dur_z": 0.4, "timing_z": -2.3, "tone": "T4", "start": 1.3}
    report = feedback_for_word([good, off], "lā mà")
    assert report.startswith("👍 lā mà:")
    assert "1 of 2" in report


def test_feedback_for_sound_ignores_length_for_full_tones():
    row = {
        "position": 1,
        "usable": True,
        "tone": "T4",
        "start": 0.5,
        "dur_z": -3.0,
        "timing_z": 1.5,
    }

    message = feedback_for_sound(row)
    timing_tip = sentence_for("timing_z", 1.5, tone="T4")
    assert timing_tip in message
    assert "holding" not in message and "short" not in message
