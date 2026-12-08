import pandas as pd
import pytest

from mandarin_tone_analyzer.analyze import add_word_info


def make_syllables():
    # two words: a disyllable (positions 1, 2) and a monosyllable (position 1)
    return pd.DataFrame(
        {
            "start": [0.50, 0.80, 2.10],
            "position": [1, 2, 1],
        }
    )


def make_stimuli():
    return pd.DataFrame({"pinyin": [" làmǎ ", "là"]})


def test_add_word_info_groups_words():
    out = add_word_info(make_syllables(), make_stimuli())
    assert out["word_id"].tolist() == [0, 0, 1]
    assert out["pinyin"].tolist() == ["làmǎ", "làmǎ", "là"]


def test_add_word_info_count_mismatch():
    stimuli = make_stimuli().iloc[:1]  # only one word, bu the table has two
    with pytest.raises(ValueError):
        add_word_info(make_syllables(), stimuli)
