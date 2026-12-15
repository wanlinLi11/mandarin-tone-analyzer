import pytest

from mandarin_tone_analyzer.word import mark_tone, word_to_stimuli


def test_two_syllables():
    row = word_to_stimuli("la2ma4").iloc[0]
    assert row["trial"] == 1
    assert row["tone_code"] == "T2+T4"
    assert row["pinyin"] == "lámà"


def test_neutral_tone_has_no_mark():
    row = word_to_stimuli("la3ma5").iloc[0]
    assert row["tone_code"] == "T3+T5"
    assert row["pinyin"] == "lǎma"


def test_one_syllable_and_capitals():
    row = word_to_stimuli(" Ma3 ").iloc[0]
    assert row["tone_code"] == "T3"
    assert row["pinyin"] == "mǎ"


def test_tone_mark_rule():
    assert mark_tone("dou", 1) == "dōu"
    assert mark_tone("gui", 4) == "guì"


@pytest.mark.parametrize("bad", ["la2ma", "lama", "la2ma4la1", "la6", ""])
def test_bad_word_raises(bad):
    with pytest.raises(ValueError):
        word_to_stimuli(bad)
