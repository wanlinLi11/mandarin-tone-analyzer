"""
Word score (0-100): 80% tips, 20% how close the curve is to the
model voice.

All numbers here are our own choices (see README):
- tips part: no tip 100, mild 60, clear 20 (feedback.TIP_POINTS);
- shape part: full points within 1.4 st, the distance 90% of native
words stay within (scripts/check_native_shape.py), zero 3 st further
(the 3 st stpe from 't Hart 1981, also used in the T1 rule).
"""

import numpy as np

from mandarin_tone_analyzer.plot import centred_curves

TIPS_WEIGHT = 0.8
SHAPE_FULL_ST = 1.4
SHAPE_ZERO_ST = SHAPE_FULL_ST + 3


def curve_distance(learner_f0, native_f0, tone_code):
    """
    Typical gap (RMSE, semitones) between the centred learner
    and native curves.

    NaN if a whole native syllable is missing: the curves cannot
    be compared fairly.
    """
    learner, native_mean, _ = centred_curves(learner_f0, native_f0, tone_code)
    if np.isnan(native_mean).any():
        return float("nan")
    return float(np.sqrt(np.nanmean((learner - native_mean) ** 2)))


def shape_points(distance_st):
    """
    100 within SHAPE_FULL_ST, 0 from SHAPE_ZERO_ST, a straight line
    in between.
    """
    if np.isnan(distance_st):
        return None
    share = (SHAPE_ZERO_ST - distance_st) / (SHAPE_ZERO_ST - SHAPE_FULL_ST)
    return 100 * min(1.0, max(0.0, share))


def word_score(tips, shape):
    """
    Combine the two parts (0-100). If one part is missing, use
    the other alone.
    """
    if tips is None and shape is None:
        return None
    if shape is None:
        return round(tips)
    if tips is None:
        return round(shape)
    return round(TIPS_WEIGHT * tips + (1 - TIPS_WEIGHT) * shape)
