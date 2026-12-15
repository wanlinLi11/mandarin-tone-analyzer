import numpy as np
import pandas as pd

from mandarin_tone_analyzer.plot import plot_learner_vs_native, word_curve

COLS = [f"st_{i}" for i in range(1, 11)]


def make_rows(first, second, n_words=1):
    """
    Fake pitch table for T2+T4 words: one row per syllables.
    """
    rows = []
    for _ in range(n_words):
        for position, syllable, values in [(1, "la", first), (2, "ma", second)]:
            row = {
                "tone_code": "T2+T4",
                "syllable": syllable,
                "position": position,
                "usable": True,
            }
            row.update(dict(zip(COLS, values)))
            rows.append(row)
    return pd.DataFrame(rows)


def test_word_curve_joins_syllables_in_order():
    rows = make_rows(np.zeros(10), np.ones(10)).iloc[::-1]
    curve = word_curve(rows, COLS)
    assert len(curve) == 20
    assert curve[0] == 0 and curve[-1] == 1


def test_plot_is_saved(tmp_path):
    native = make_rows(np.linspace(-2, -3, 10), np.linspace(3, 0, 10), n_words=3)
    learner = make_rows(np.zeros(10), np.zeros(10))
    learner.loc[0, "st_3"] = np.nan
    out = tmp_path / "plot.png"

    plot_learner_vs_native(learner, native, "T2+T4", "lámà", out, practise=(1,))
    assert out.exists() and out.stat().st_size > 0
