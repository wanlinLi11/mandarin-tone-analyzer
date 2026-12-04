"""Turn a learner's measurements into a teacher-style report"""


from mandarin_tone_analyzer.feedback import feedback_for_word
from mandarin_tone_analyzer.scoring import add_zscore, score_duration, score_timing


def add_word_info(df, stimuli):
    """ "Add word_id and pinyin to each sound, matching words to stimuli by order"""
    df = df.sort_values("start").reset_index(drop=True)
    df["word_id"] = (df["position"] == 1).cumsum() - 1
    n_words = df["word_id"].max() + 1
    if n_words != len(stimuli):
        raise ValueError(f"Found {n_words} words but {len(stimuli)} stimuli: check the recording")
    df["pinyin"] = stimuli["pinyin"].str.strip().to_numpy()[df["word_id"]]
    return df


def build_report(learner, native, learner_align, native_align, stimuli):
    """Score a learner against the native reference and return the full report"""
    df = add_word_info(add_zscore(learner), stimuli)
    df = score_duration(df, add_zscore(native))
    df = score_timing(df, learner_align, native_align)
    reports = []
    for _, word in df.groupby("word_id"):
        rows = [row for _, row in word.iterrows()]
        reports.append(feedback_for_word(rows, word["pinyin"].iloc[0]))
    return "\n\n".join(reports)
