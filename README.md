# Mandarin Tone Analyzer 

[![CI](https://github.com/wanlinLi11/mandarin-tone-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/wanlinLi11/mandarin-tone-analyzer/actions/workflows/ci.yml)

A reproducible Python + Praat pipeline that measures Mandarin Chinese tone contours (F0) and creak from recorded speech. 


## What this project does
This project takes audio recordings of Mandarin syllables and produces cleaned, speaker-normalised pitch contours for each lexical tone. 
It uses automatic segmentation, pitch extraction with error filtering, and semitone normalisation, and it measures creak as a separate cue for Tone 3. 
It is a single-speaker case study (the author, a native speaker) using nonsense syllables (la, ma) in all tone combinations. 
The pipeline is speaker-independent, so other voices, learners or TTS output can be added without code changes. 
It also scores learner-style productions against the native reference and compares explainable F0 features with a self-supervised speech model (Chinese HuBERT). 


## Data
- **Speaker:** one female native speaker of Mandarin (the author)
- **Stimuli:** nonsense syllables *la* and *ma*, chosen to keep segmental effects minimal. 
    - 80 disyllables (*la-ma*): 20 tone combinations × 4 repetitions, including neutral tone (T5) in second position
    - 32 monosyllables: 16 *la* + 16 *ma*, covering T1 - T4
    - 112 tokens in total, presented in randomised order
- **Recording:** one WAV file (`data/raw/EMMA_native_nonlex.wav`), 44.1 kHz, mono
- **Stimulus list:** `config/stimuli_nonlex.csv` (trial, tone code, pinyin)
- **Annotation:** automatic segmentation, then manual checking in Praat. Labelling rules are in `docs/annotation_guidelines.md`
- **Learner-style set:** a second recording (`data/raw/EMMA_errors_nonlex.wav`) of the same stimuli in a new random order, deliberately imitating typical non-native tone errors. 105 tokens, labelled perceptually (`perceived_tone`) *before* any scoring. Labels are in `config/stimuli_errors.csv`. 

Raw audio is not included in this repository. 


## Method
The pipeline runs in these steps (Python, using Praat via `parselmouth`):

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

9. **Scoring** (`scoring.py`, `embeddings.py`): each learner syllable is compared with the native reference for the same tone combination and position.
- Speaker normalisation: semitone points converted to z-scores per recording (Rose, 1987), so no numbers are set by hand per speaker.
- Features: shape distance (RMSE to the native mean contour), duration (log duration minus the recording mean, i.e. speaking-rate normalised) and timing (loc_ratio of the turning point). 
- Model: logistic regression, 5-fold cross-validation grouped by word (both syllables of a word always in the same fold). Metric: ROC AUC against the perceptual labels. 
- Benchmark: Chinese HuBERT (`TencentGameMate/chinese-hubert-base`, layer 9; Hsu et al., 2021), averaged over the beginning, middle and end of each syllable, reduced with PCA, same classifier and folds.
- Own choices: 3-part pooling, PCA to 20 components, speaking-rate normalisation by recording mean. 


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

### Scoring evaluation
| Features | AUC | Above baseline |
|---|---|---|
| Target tone only (no audio) | 0.83 | - |
| + F0 features (shape, duration, timing) | **0.87** | **+0.04** |
| + Chinese HuBERT (3-part pooling) | 0.86 | +0.03 |
| + Chinese HuBERT (mean pooling) | 0.83 | +0.00 |

On their own (no target tone), the F0 features reach AUC 0.63 (shape), 0.53 (duration), 0.57 (timing) and 0.79 combined. 
Duration and timing z-scores use a pooled within-group standard deviation (own choice), because each native group has only ~4 tokens. With per-group standard deviations, timing scored below chance (AUC 0.46); with pooling it reaches 0.57. 

- **Trivial baseline first:** knowing only the intended tone already gives AUC 0.83, because the errors cluster on T2, T3 and T4. Acoustic features alone reached 0.77, mostly by learning the same thing. The real contribution of a method is what it adds above the baseline. 
- **F0 features vs HuBERT:** explainable F0 features match or slightly beat off-the-shelf HuBERT at a fraction of the compute, and they can say *why* a tone is wrong (e.g. an early T4 peak).
- **Pooling matters:** keeping beginning, middle and end helped HuBERT (+0.03 vs mean pooling), consistent with tone being a movement over time.
- **Single features are weak:** shape 0.63, duration 0.54, timing 0.46 on their own. 



## Limitations
- **Single speaker:** all data come from one native speaker (the author), so results describe one voice, not Mandarin in general. The pipeline itself is speaker-independent. 
- **Small samples:** 4 repetitions per disyllabic combination; some cells (e.g. isolated T3, T5 contexts) have very few usable tokens.
- **Nonsense syllables:** *la/ma* minimise segmental effects but are not real words; lexical items may behave differently.
- **Creak and missing F0:** creaky T3 often has no measurable F0, so T3 contours are under-represented. "% unvoiced" is only a proxy for creak, not a direct voice-quality measure.
- **Residual pitch errors:** two T3+T5 tokens keep a high onset artefact after cleaning. 
- **Time normalisation:** contours are compared on 10 normalised points, which hides timing. Duration and turning-point alignment are therefore measured separately. 
- **Turning points depend on smoothing:** settings follow ProsodyPro defaults; very flat tones (T1) or creaky stretches can produce unstable turning points.
- **Some T3 syllables** (mainly word-final and before T4) are excluded from height and slope because creak leaves too few F0 points. 
- **No significant tests:** contour, duration and alignment results are descriptive, and AUC differences have no confidence intervals yet. 
- **Evaluation size:** one speaker and about 150 scored syllables, so differences of a few AUC points are within noise. HuBERT was not fine-tuned. 
- **Native reference:** includes the native token being scored (leave-one-out is future work), and there is no reference for word-final T3 because of creak. 


## How to run
Requires Python >= 3.9 and [uv](https://docs.astral.sh/uv/)

```bash
git clone <repo-url>
cd mandarin-tone-analyzer
uv sync
```

Pipeline (run in order, from the project root). Example for one native and one learner recording:

**1. Native reference**
```bash
# automatic segmentation -> TextGrid (then check boundaries by hand in Praat)
uv run python src/mandarin_tone_analyzer/segment.py data/raw/EMMA_native_nonlex.wav config/stimuli_nonlex.csv data/processed/EMMA_native_nonlex.TextGrid 

# F0 extraction, cleaning, semitones 
uv run python src/mandarin_tone_analyzer/pitch.py data/processed/EMMA_native_nonlex_checked.TextGrid data/raw/EMMA_native_nonlex.wav data/processed/f0_EMMA_native_nonlex.csv

# turning points and alignment
uv run python src/mandarin_tone_analyzer/alignment.py data/raw/EMMA_native_nonlex.wav data/processed/f0_EMMA_native_nonlex.csv data/processed/alignment_EMMA_native_nonlex.csv --figure docs/figures/alignment_EMMA_native_nonlex.png

# descriptive figures 
uv run python src/mandarin_tone_analyzer/plot.py        # contour figures
uv run python src/mandarin_tone_analyzer/creak.py       # creak summary and figure
uv run python src/mandarin_tone_analyzer/features.py    # duration and boundary heatmap
```

**2. Learner recording:** run `segment.py`, `pitch.py` and `alignment.py` in the same way, with the learner files (`EMMA_errors_nonlex`, `config/stimuli_errors.csv`).

**3. Scoring**
```bash
# optional: HuBERT embeddings (benchmark)
uv run python src/mandarin_tone_analyzer/embeddings.py

uv run python src/mandarin_tone_analyzer/scoring.py \
    data/processed/f0_EMMA_native_nonlex.csv \
    data/processed/f0_EMMA_errors_nonlex.csv \
    config/stimuli_errors.csv \
    data/processed/alignment_EMMA_native_nonlex.csv \
    data/processed/alignment_EMMA_errors_nonlex.csv \
    --hubert data/processed/hubert3_EMMA_errors_nonlex.csv
```

Outputs: F0 and alignment tables in `data/processed/`, figures in `figures/` and `docs/figures/`, and AUC results printed to the terminal. 

Raw audio is not included, so to run the pipeline you need your own recording plus a checked TextGrid. 


## Project structure

```
mandarin-tone-analyzer/
    config/
        stimuli_nonlex.csv          # stimulus list (trial, tone code, pinyin)
        stimuli_errors.csv          # learner-style set with perceptual labels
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
        scoring.py                  # z-scores, native reference, features, evaluation
        embeddings.py               # Chinese HuBERT embeddings (benchmark)
    tests/                          # pytest unit tests
    pyproject.toml
    README.md
    LICENSE
```

## Licence
Code: MIT (see `LICENSE`). Recordings are not included and not licensed for reuse.  


## References
Hirst, D. (2011). The analysis by synthesis of speech melody: from data to models. *Journal of Speech Sciences*, 1(1), 55-83. 

Hsu, W.-N., Bolte, B., Tsai, Y.-H. H., Lakhotia, K., Salakhutdinov, R., & Mohamed, A. (2021). HuBERT: Self-supervised speech representation learning by masked prediction of hidden units. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 29, 3451-3460. 

Rose, P. (1987). Considerations in the normalisation of the fundamental frequency of linguistic tone. *Speech Communication*, 6(4), 343-352.

Xu, Y. (1997). Contextual tonal variations in Mandarin. *Journal of Phonetics*, 25, 61-83.

Xu, Y. (1998). Consistency of tone-syllable alignment across different syllable structures and speaking rates. *Phonetica*, 55(4), 179-203.

Xu, Y. (2001). Fundamental frequency peak delay in Mandarin. *Phonetica*, 58(1-2), 26-52.

Xu, Y. (2013). ProsodyPro: A tool for large-scale systematic prosody analysis. *Proceedings of Tools and Resources for the Analysis of Speech Prosody (TRASP 2013)*, Aix-en-Provence, France, 7-10.

Xu, Y., & Wang, Q. E. (2001). Pitch targets and their realization: Evidence from Mandarin Chinese. *Speech Communication*, 33(4), 319-337.

