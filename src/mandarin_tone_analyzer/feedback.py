"""Turn measured z-scores into readable feedback sentences."""

import math

import pandas as pd

# Own choice: |z| < 1 is within normal native variation, 1-2 is a mild
# deviation, > 2 is a clear deviation (common rule of thumb for z-scores).
MILD = 1.0
CLEAR = 2.0


def describe_z(z):
    """Return 'ok', 'mild' or 'clear' for one z-score (None is missing)."""
    if z is None or math.isnan(z):
        return None
    size = abs(z)
    if size < MILD:
        return "ok"
    if size < CLEAR:
        return "mild"
    return "clear"


DURATION_TEXT = {
    "short": "You're saying this sound a little quickly. "
    "Take your time and let it ring out a bit longer.",
    "long": "You're holding this sound a little long. "
    "Say it a bit more lightly, so it flows into the next one.",
}


# Timing of the pitch turn (Xu 1998; Xu 2001): T2 and T3 = low point (valley).
# T4 = high point (peak). T1 and T5 have no turning point, so no timing advice.
TIMING_TEXT = {
    "T2": {
        "early": "Your voice is going up nicely, but it lifts off a bit too soon. "
        "Stay low for a moment first, then let your voice rise, as if asking 'huh?'.",
        "late": "Your voice gets up there in the end, but it starts rising a bit late. "
        "Start climbing straight away, so your voice is high by the end of the sound.",
    },
    "T3": {
        "early": "Good, your voice is going nice and low! "
        "Just stay down there a little longer. Relax and let your voice sit low.",
        "late": "Your voice finds the bottom, but a bit late. "
        "Try dropping down sooner. Staying low is the key to this sound.",
    },
    "T4": {
        "early": "Your voice drops nice and clearly, well done! It just drops a bit early. "
        "Start high and hold it for a moment, then drop, like a firm 'No!'.",
        "late": "Your voice drops nice and clearly, well done! It just drops a bit late. "
        "Let your voice fall sooner, like a firm 'No!'.",
    },
}


MILD_LEAD = "Almost there!"
CLEAR_LEAD = "Let's practise this one:"
LEVEL_LABEL = {
    "mild": MILD_LEAD + " ",
    "clear": CLEAR_LEAD + " ",
}


def sentence_for(measure, z, tone=None):
    """Return learner-friendly feedback for one measure, or None if nothing to say.

    Length tips only for the T5, and only when it is too long, always at the mild level:
    duration alone barely identifies the other tones (Kuo et al., 2008; own AUC 0.53),
    so it would mostly give false alarms (own choice).
    """
    level = describe_z(z)
    if level is None or level == "ok":
        return None
    if measure == "dur_z":
        if tone != "T5" or z <= 0:
            return None
        return LEVEL_LABEL["mild"] + DURATION_TEXT["long"]
    if measure == "timing_z":
        if tone not in TIMING_TEXT:
            return None
        return LEVEL_LABEL[level] + TIMING_TEXT[tone]["late" if z > 0 else "early"]
    raise ValueError(f"Unknown measure: {measure}")


POSITION_NAME = {1: "first sound", 2: "second sound"}

PRAISE_TEXT = [
    "Perfect! This one sounds just like a native speaker.",
    "Excellent, keep it exactly like this!",
    "Spot on! Your voice moves just the right way here.",
]

SHAPE_TIP = {
    "T1": "Keep your voice high and level, like holding one long note.",
    "T2": "Let your voice rise clearly, like asking 'what?'.",
    "T3": "Let your voice go down low and stay there.",
    "T4": "Start high and let your voice drop firmly, like saying 'no!'.",
    "T5": "Say it short and light, without stress.",
}


def shape_sentence(z, tone):
    """Tip when the pitch movement is far from native
    (only too-far counts)."""
    if z is None or pd.isna(z) or z <= MILD:
        return None
    lead = MILD_LEAD if z <= CLEAR else CLEAR_LEAD
    return f"{lead} The pitch movement isn't quite right yet. {SHAPE_TIP.get(tone, '')}".strip()


MOVEMENT_PROBLEM = {
    "T2": (
        "Your voice doesn't go up enough yet, "
        "so it sounds too flat and may be heard as a different word."
    ),
    "T3": ("Your voice doesn't go low enough yet, so it may be heard as a different word."),
    "T4": (
        "Your voice doesn't go down enough yet, "
        "so it sounds too flat and may be heard as a different word."
    ),
}
SANDHI_PROBLEM = (
    "In this word, the first syllable should go up, not stay low.Yours doesn't go up enough yet."
)
SANDHI_TIP = SHAPE_TIP["T2"]


def fallback(row, tone):
    """
    Old RMSE shape tip, but never for T3 or T1:

    T3: its curve is often incomplete(creak).
    T1: the shape tip gave many false tips on correct T1 (22/37 in teh errors set);
    T1 is judged by its own height rule instead(own choice).
    """
    if tone in ("T3", "T1"):
        return None
    return shape_sentence(row.get("shape_z"), tone)


# Hart (1981): listeners need about 3 st to reliably hear a pitch
# difference in speech. Used as the T1 cut-off (own choice to apply it here).

T1_MAX_DIFF_ST = 3.0

T1_PROBLEM = {
    "low": "Your voice isn't high enough yet, so it may be heard as a different word.",
    "fall": "Your voice drops at the end, so it may be heard as a different word.",
}


def t1_sentence(row):
    """
    Mild tip for T1 if its late part is clearly lower, or clearly more falling,
    than native T1 in the same tone combination and position (own choice).
    Late part = points 6-10 (Xu & Wang, 2001).
    No tip if a measure is missing.
    """
    high = row.get("t1_late_high_st", float("nan"))
    slope = row.get("t1_late_slope_st", float("nan"))
    high_native = row.get("t1_high_native", float("nan"))
    slope_native = row.get("t1_slope_native", float("nan"))

    if pd.isna(high) or pd.isna(slope) or pd.isna(high_native) or pd.isna(slope_native):
        return None
    if high_native - high >= T1_MAX_DIFF_ST:
        problem = T1_PROBLEM["low"]
    elif slope_native - slope >= T1_MAX_DIFF_ST:
        problem = T1_PROBLEM["fall"]
    else:
        return None
    return f"{MILD_LEAD} {problem} {SHAPE_TIP['T1']}"


T2_DIP_PROBLEM = (
    "Your voice dips down too low before it rises, so, it may be heard as a different word."
)

T2_DIP_TIP = "Don't dip down first: go straight up, like aksing 'what?'."

T2_FLAT_PROBLEM = "Your voice stays high from the start, so it may be heard as a different word."

T2_FLAT_TIP = "Start a little lower, then let it rise, like asking 'what?'."


def t2_dip_sentence(row):
    """
    Mild tip if the T2 valley looks like another tone (own choice of lines,
    cues from Shen & Lin, 1991; Moore & Jongman, 1997):
    - deeper AND later than the native middle half -> sounds like T3;
    - higher AND earlier than the native middle 80% (no real dip) -> sounds
    like T1.
    """
    keys = ["t2_low_st", "t2_turn", "t2_low_line", "t2_turn_line", "t2_high_line", "t2_early_line"]
    values = [row.get(k, float("nan")) for k in keys]
    if any(pd.isna(v) for v in values):
        return None
    low, turn, low_line, turn_line, high_line, early_line = values
    if low < low_line and turn > turn_line:
        return f"{MILD_LEAD} {T2_DIP_PROBLEM} {T2_DIP_TIP}"
    if low > high_line and turn < early_line:
        return f"{MILD_LEAD} {T2_FLAT_PROBLEM} {T2_FLAT_TIP}"
    return None


def movement_sentence(row):
    """
    Tone tip based on the size of the rise (T2), fall (T4) or low (half T3),
    compared with native speech for the same tone combination
    (own choice, intelligibility-based).

    Strong tip below 1 st, mild tip below half the native size, no tip otherwise
    (a bigger movement than native is fine).

    T5 gets no pitch tip: its pitch mostly follows the previous tone (Chen & Xu, 2006).

    The first T3 of a T3+T3 word is judged like T2, because sandhi makes it rise (Xu, 1997).
    A first T3 before another tone is judged by how low it goes;
    its rise afterwards is not judged. A full T3 (second position or single syllable)
    is judged by how low it goes (Shen & Lin, 1991).

    T1 is judged by the height and slope of its late part (see t1_sentence).

    T3 and T1 never gets the RMSE shape tip; other tones without a measure fall back to it.
    """
    tone = row.get("tone")
    if tone == "T5":
        return None
    # only sandhi T3 has a t2_rise_st value (see add_t2_rise)
    sandhi = tone == "T3" and not pd.isna(row.get("t2_rise_st", float("nan")))

    # only half T3 has a t3_low_st value (see add_t3_low)
    half_t3 = tone == "T3" and not pd.isna(row.get("t3_low_st", float("nan")))

    # only full T3 has a t3_full_low_st value (see add_t3_full_low)
    full_t3 = tone == "T3" and not pd.isna(row.get("t3_full_low_st", float("nan")))

    if tone == "T2" or sandhi:
        size, native = row.get("t2_rise_st", float("nan")), row.get("t2_rise_native", float("nan"))
    elif half_t3:
        size = -row.get("t3_low_st", float("nan"))
        native = -row.get("t3_low_native", float("nan"))
    elif full_t3:
        size = -row.get("t3_full_low_st", float("nan"))
        native = -row.get("t3_full_low_native", float("nan"))
    elif tone == "T4":
        size = -row.get("t4_fall_st", float("nan"))  # minus: a fall becomes a positive size
        native = -row.get("t4_fall_native", float("nan"))
    elif tone == "T1":
        return t1_sentence(row)
    else:
        return fallback(row, tone)
    if pd.isna(size) or pd.isna(native):
        return fallback(row, tone)
    if size < 1:
        lead = CLEAR_LEAD
    elif size < native / 2:
        lead = MILD_LEAD
    elif tone == "T2":
        return t2_dip_sentence(row)
    else:
        return None
    if sandhi:
        return f"{lead} {SANDHI_PROBLEM} {SANDHI_TIP}"
    return f"{lead} {MOVEMENT_PROBLEM[tone]} {SHAPE_TIP.get(tone, '')}".strip()


def feedback_for_sound(row, n_syllables=2):
    """Return a teacher-style message for one sound (one row of the scored table).

    Pitch shape comes first, because it decides which tone is heard (intelligibility).
    Otherwise only the most important tip is shown (largest |z|).
    """
    if n_syllables == 1:
        where = "This word"
    else:
        where = POSITION_NAME.get(row["position"], "This sound").capitalize()
    if not row.get("usable", True):
        return f"🎧 {where}: I couldn't hear this one clearly. Could you record it once more?"

    shape_tip = movement_sentence(row)
    if shape_tip is not None:
        return f"🎯 {where}: {shape_tip}"

    candidates = [
        (row.get("dur_z"), sentence_for("dur_z", row.get("dur_z"), tone=row.get("tone"))),
        (row.get("timing_z"), sentence_for("timing_z", row.get("timing_z"), tone=row.get("tone"))),
    ]

    tips = [(abs(z), text) for z, text in candidates if text is not None]
    if not tips:
        praise = PRAISE_TEXT[int(row.get("start", 0) * 1000) % len(PRAISE_TEXT)]
        return f"✅ {where}: {praise}"
    _, best_tip = max(tips)
    return f"🎯 {where}: {best_tip}"


def feedback_for_word(rows, pinyin):
    """Return a short teacher-style report for one word (its rows, in order)"""
    n = len(rows)
    lines = [feedback_for_sound(row, n_syllables=n) for row in rows]
    n_perfect = sum(line.startswith("✅") for line in lines)
    if n_perfect == n:
        header = f"🌟 {pinyin}: Wonderful, this whole word sounds great!"
    elif n_perfect == 0:
        header = f"💪 {pinyin}: Good effort! Let's polish this word together."
    else:
        verb = "is" if n_perfect == 1 else "are"
        header = f"👍 {pinyin}: Nice work, {n_perfect} of {n} sounds {verb} already spot on!"
    return "\n".join([header] + ["  " + line for line in lines])


def practise_positions(rows):
    """
    Positions (1, 2) of the syllables that got a tip,
    for the red shade in the plot.
    """
    n = len(rows)
    return tuple(
        row["position"] for row in rows if feedback_for_sound(row, n_syllables=n).startswith("🎯")
    )


TIP_POINTS = {"none": 100, "mild": 60, "clear": 20}  # Own choice, see README


def sound_points(line):
    """
    Points for one feedback line: no tip 100, mild tip 60, clear tip 20.

    A sound we couldn't hear gets None: it is left out of the score, because a bad
    recording is not a pronunciation error.
    """
    if line.startswith("✅"):
        return TIP_POINTS["none"]
    if line.startswith("🎯"):
        return TIP_POINTS["mild"] if MILD_LEAD in line else TIP_POINTS["clear"]
    return None


def tips_score(rows):
    """
    Average points over the sounds of one word (0-100), or None if none was
    heard.
    """
    n = len(rows)
    points = [sound_points(feedback_for_sound(row, n_syllables=n)) for row in rows]
    points = [p for p in points if p is not None]
    return sum(points) / len(points) if points else None
