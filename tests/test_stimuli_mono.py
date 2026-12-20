import pandas as pd

from mandarin_tone_analyzer.stimuli import load_stimuli


def test_load_stimuli_one_syllable_only(tmp_path):
    """
    A list with only one-syllable words must load (bug found in the web demo).
    """
    path = tmp_path / "word.csv"
    pd.DataFrame(
        {
            "trial": [1],
            "tone_code": ["T4"],
            "pinyin": ["là"],
        }
    ).to_csv(path, index=False)

    df = load_stimuli(path)

    assert df.loc[0, "tone1"] == "T4"
    assert pd.isna(df.loc[0, "tone2"])
    assert df.loc[0, "n_syllables"] == 1
