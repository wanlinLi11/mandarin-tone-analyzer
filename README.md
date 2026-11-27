# Mandarin Tone Analyzer 

[![CI](https://github.com/wanlinLi11/mandarin-tone-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/wanlinLi11/mandarin-tone-analyzer/actions/workflows/ci.yml)

A reproducible Python + Praat pipeline that measures Mandarin Chinese tone contours (F0) and creak from recorded speech. 


## What this project does
This project takes audio recordings of Mandarin syllables and produces cleaned, speaker-normalised pitch contours for each lexical tone. 
It uses automatic segmentation, pitch extraction with error filtering, and semitone normalisation, and it measures creak as a separate cue for Tone 3. 
It is a single-speaker case study (the author, a native speaker) using nonsense syllables (la, ma) in all tone combinations. 
The pipeline is speaker-independent, so other voices, learners or TTS output can be added without code changes. 


## Data
- **Speaker:** one female native speaker of Mandarin (the author)
- **Stimuli:** nonsense syllables *la* and *ma*, chosen to keep segmental effects minimal. 
    - 80 disyllables (*la-ma*): 20 tone combinations × 4 repetitions, including neutral tone (T5) in second position
    - 32 monosyllables: 16 *la* + 16 *ma*, covering T1 - T4
    - 112 tokens in total, presented in randomised order
- **Recording:** one WAV file (`data/raw/EMMA_native_nonlex.wav`), 44.1 kHz, mono
- **Stimulus list:** `config/stimuli_nonlex.csv` (trial, tone code, pinyin)
- **Annotation:** automatic segmentation, then manual checking in Praat. Labelling rules are in `docs/annotation_guidelines.md`

Raw audio is not included in this repository. 


## Method
The pipeline runs in four steps (Python, using Praat via `parselmouth`):

1. **Segmentation** (`segment.py`): tokens detected automatically with Praat's silence detection, then syllable boundaries checked and corrected in a Praat TextGrid.
2. **Pitch extraction** (`pitch.py`): F0 measured at 10 time-normalised points per syllable (first and last 10% trimmed), using autocorrelation (time step 5 ms). 
3. **Cleaning** (`pitch.py`): 
    - Speaker-specific pitch range set in two passes (0.75 x Q1 to 1.5 x Q3; Hirst, 2011), giving 132-339 Hz.
    - Octave jumps removed: points more than 5 semitones from the syllable median.
    - Syllables with more than 3 of 10 points missing were marked as not usable (153 of 192 usable). 
4. **Normalisation** (`pitch.py`): F0 converted to semitones relative to the speaker's median F0 (201.6 Hz), so contours can be compared across speakers. 

5. **Creak measure** (`creak.py`): percentage of points without detectable F0, by tone and position, used as a proxy for creaky voice. 

6. **Duration** (`features.py`): syllable duration from the checked TextGrid boundaries; for disyllables, syllable 1 duration as a proportion of the whole word (syllable 2 = 1 - ratio). 

7. **Tonal alignment** (`alignment.py`): timing of F0 turning points relative to the syllable boundary in disyllables (negative = before the boundary; Xu & Wang, 2001), following ProsodyPro 5.8.0 (Xu, 2013):
- F0 sampled every 10 ms; pitch range 0.58-1.85 x median F0; spikes trimmed (3 passes) and smoothed with a 70 ms triangular window.
- Turning point: Gaussian-weighted quadratic fit (± 20 ms) around the F0 maximum or minimum; for interpolated creaky or voiceless stretches, the centre of the stretch. 
- One relevant point per tone: valley for T2 and T3, peak for T4. T1 and T5 have no turning point by definition. 
- Size of the turn in semitones (into and out of the turning point).
- Location is reported in ms from the boundary and as a proportion of the syllable (ProsodyPro's loc_ratio). 
- Own choices: autocorrelation F0 instead of ProsodyPro's pulse marking; turning points within 15 ms of a syllable edge are flagged as "edge" (no real turn). 

8. **Height and slope** (`features.py`): for every usable syllable, height = mean F0 in semitones (relative to the speaker's median), and slope = linear fit through the 10 semitone points, in semitones per second. These describe T1 and T5, which have no turning point. 


## Results

### Tone contours
![mean contours](docs/figures/mean_contours_st.png)
- **T1** is high and level (about +1 st), **T3** is the lowest (down to about -4.5 st), **T2** dips then rises, and **T4** falls about 4-5 st.
- **T4 starts higher than T1**, unlike the textbook 5-level description where both start at "5".
- The whole tone space spans about 8 semitones.
- Isolated and final T3 are not shown (n<3): most of these tokens are creaky and have no measurable F0 (see creak below). 

### Neutral tone (T5)
![T5 by preceding tone](docs/figures/t5_by_preceding_st.png)
- T5 has no contour of its own: it continues the pitch movement of the preceding tone. It rises after T2 (to about +5.5 st) and T3 (to about +2.5 st), falls after T4 (to about -3 st), and drifts down from high after T1 (to about -1 st).
- n=4 tokens per context, so these patterns are descriptive. 

### Creak
![creak by tone](docs/figures/creak_by_tone.png)
- F0 was unmeasurable in 30-49% of T3 points vs <= 11% for other tones, highest in isolated and final T3, consistent with creak as a T3 cue.
- A smaller final-position effect (+4-6 points) appears across all tones. 

### Syllable duration and boundary position
![Boundary position heatmap](docs/figures/duration_ratio_heatmap.png)
- The syllable boundary in disyllables depends mainly on the **second tone**: syllable 1 takes 40-47% of the word before T1-T3, but 51-59% before T4 and neutral T5.
- Isolated T3 is the longest syllable (mean 478 ms) and isolated T4 the shortest (182 ms)
- Neutral tone (T5, 254 ms) is about 35% shorter than final full tones (T1-T3, 379-412 ms)

### Tonal alignment
![Turning-point alignment](docs/figures/alignment_EMMA_native_nonlex.png)
- **Peak delay:** the T4 peak always falls after the boundary, about +100 to +130 ms after T1/T2 and about +55 ms after T3/T4; consistent with Xu (2001).  
- The **T2 dip** is stable at about -130 to -145 ms before the boundary, and earlier before T3 (-219 ms); consistent with stable tone-syllable alignment (Xu, 1998). 
- **T3 before T2:** the valley comes later (-87 ms), consistent with T3 sandhi. 
- **Final T3** has no real turning point: F0 keeps falling to the end of the word (often creaky), so it is better described by its size of fall (10-12 st) than by timing. 
- Grey points are edge values; n=4 tokens per combination. 

### Height and slope
- **T1** is level (slope within ±2 st/s), but lower in isolation and in T1+T1 (about 0 st) than before other tones (about +2 st).
- **T5** follows the preceding tone: it falls after T1, keeps rising and stays high after T2, and is low and flat after T4 (consistent with carryover effect, Xu, 1997).
- **T4** falls steeply in all contexts (about -19 to -27 st/s). 

## Limitations
- **Single speaker:** all data come from one native speaker (the author), so results describe one voice, not Mandarin in general. The pipeline itself is speaker-independent. 
- **Small samples:** 4 repetitions per disyllabic combination; some cells (e.g. isolated T3, T5 contexts) have very few usable tokens.
- **Nonsense syllables:** *la/ma* minimise segmental effects but are not real words; lexical items may behave differently.
- **Creak and missing F0:** creaky T3 often has no measurable F0, so T3 contours are under-represented. "% unvoiced" is only a proxy for creak, not a direct voice-quality measure.
- **Residual pitch errors:** two T3+T5 tokens keep a high onset artefact after cleaning. 
- **Time normalisation:** contours are compared on 10 normalised points, which hides timing. Duration and turning-point alignment are therefore measured separately. 
- **Turning points depend on smoothing:** settings follow ProsodyPro defaults; very flat tones (T1) or creaky stretches can produce unstable turning points.
- **Some T3 syllable** (mainly word-final and before T4) are excluded from height and slope because creak leaves too few F0 points. 
- **Descriptive only:** no statistical tests yet. 


## How to run
Requires Python >= 3.9 and [uv](https://docs.astral.sh/uv/)

```bash
git clone <repo-url>
cd mandarin-tone-analyzer
uv sync
```

Pipeline (run in order, from the project root):
```bash
uv run python src/mandarin_tone_analyzer/pitch.py       # extract, clean, normalise F0
uv run python src/mandarin_tone_analyzer/plot.py        # contour figures
uv run python src/mandarin_tone_analyzer/creak.py       # creak summary and figure
uv run python src/mandarin_tone_analyzer/features.py    # duration and boundary heatmap
uv run python src/mandarin_tone_analyzer/alignment.py   # turning points and alignment figure 
```
Outputs: `data/processed/f0_EMMA_native_nonlex.csv`, `data/processed/alignment_EMMA_native_nonlex.csv` and `figures/`

Raw audio is not included, so to run the pipeline you need your own recording plus a checked TextGrid. 


## Project structure

```
mandarin-tone-analyzer/
    config/
        stimuli_nonlex.csv          # stimulus list (trial, tone code, pinyin)
    data/                           # not included (private): audio, TextGrids, F0 tables 
    docs/
        annotation_guidelines.md    # labelling rules and decisions 
        figures/                    # figures shown in this README
    src/mandarin_tone_analyzer/
        __init__.py                 # marks the folder as a Python package
        stimuli.py                  # load stimulus list
        segment.py                  # automatic segmentation
        pitch.py                    # F0 extraction, cleaning, semitones
        plot.py                     # contour figures
        creak.py                    # creak proxy
        features.py                 # syllable duration and boundary position
        alignment.py                # F0 turning points and tonal alignment 
    pyproject.toml
    README.md
    LICENSE
```

## Licence
Code: MIT (see `LICENSE`). Recordings are not included and not licensed for reuse.  


## References
Hirst, D. (2011). The analysis by synthesis of speech melody: from data to models. *Journal of Speech Sciences*, 1(1), 55-83. 

Xu, Y. (1997). Contextual tonal variations in Mandarin. *Journal of Phonetics*, 25, 61-83.

Xu, Y. (1998). Consistency of tone-syllable alignment across different syllable structures and speaking rates. *Phonetica*, 55(4), 179-203.

Xu, Y. (2001). Fundamental frequency peak delay in Mandarin. *Phonetica*, 58(1-2), 26-52.

Xu, Y. (2013). ProsodyPro: A tool for large-scale systematic prosody analysis. *Proceedings of Tools and Resources for the Analysis of Speech Prosody (TRASP 2013)*, Aix-en-Provence, France, 7-10.

Xu, Y., & Wang, Q. E. (2001). Pitch targets and their realization: Evidence from Mandarin Chinese. *Speech Communication*, 33(4), 319-337.

