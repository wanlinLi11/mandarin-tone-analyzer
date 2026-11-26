# Mandarin Tone Analyzer 

A reproducible Python + Praat pipeline that measures Mandarin Chinese (Mandarin) tone contours (F0) and creak from recorded speech. 


## What this project does
This project takes audio recordings of Mandarin syllables and produces cleaned, speaker-normalised pitch contours for each lexical tone. 
It uses automatic segmentation, pitch extraction with error filtering, and semitone normalisation, and it measures creak as a seperate cue for Tone 3. 
It is a single-speaker case study (the author, a native speaker) using nonsense syllable (la, ma) in all tone combinations. 
The pipeline is speaker-independent, so other voices, learners of TTS output can be added without code changes. 


## Data
- **Speaker:** one female native speaker of Mandarin (the author)
- **Stimuli:** nonsense syllables *la* and *ma*, chosen to keep segmental effects minimal. 
    - 80 disyllables (*la-ma*): 20 tone combinations × 4 repetitions, including neutral tone (T5) in second position
    - 32 monosyllables: 16 *la* + 16 *ma*, covering T1 - T4
    - 112 tokens in total, presented in randomised order
- **Recording:** one WAV file (`data/raw/EMMA_native_nonlex.wav`), 44.1 Hz, mono
- **Stimulus list:** `config/stimuli_nonlex.csv` (trial, tone code, pinyin)
- **Annotation:** automatic segmentation, then manual checking in Praat. Labelling rules are in `docs/annotation_guidelines.md`

Raw audio is not included in this repository. 


## Method
The pipeline runs in four steps (Python, using Praat via `parselmouth`):

1. **Segmentation** (`segment.py`): tokens detected automatically with Praat's silence detection, then syllable boundaries checked and corrected by hand in TextGrid.
2. **Pitch extraction** (`pitch.py`): F0 measured at 10 time-normalised points per syllable (first and last 10% trimmed), using autocorrelation (time step 5 ms). 
3. **Cleaning** (`pitch.py`): 
    - Speaker-specific pitch range set in two passes (0.75 x Q1 to 1.5 x Q3; Hirst, 2011), giving 132-339 Hz.
    - Octave jumps removed: points more than 5 semitones from the syllable median.
    - Syllables with more than 3 of 10 points missing were marked as not usable (153 of 192 usable). 
4. **Normalisation** (`pitch.py`): F0 converted to semitones relative to the speaker's median F0 (201.6 Hz), so contours can be compared across speakers. 

**Creak measure** (`creak.py`): percentage of points without detectable F0, by tone and position, used as a proxy for creaky voice. 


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


## Limitations
- **Single speaker:** all data come from one native speaker (the author), so results describe one voice, not Mandarin in general. The pipeline itself is speaker-independent. 
- **Small samples:** 4 repetitions per disyllabic combination; some cells (e.g. isolated T3, T5 contexts) have very few usable tokens.
- **Nonsense syllables:** *la/ma* minimise segmental effects but are not real words; lexical items may behave differently.
- **Creak and missing F0:** creaky T3 often has no measurable F0, so T3 contours are under-represented. "% unvoiced" is only a proxy for creak, not a direct voice-quality measure.
- **Residual pitch errors:** two T3+T5 tokens keep a high onset artefact after cleaning. 
- **Time normalisation:** contours are compared on 10 normalised points, which hides syllable duration and turning-point timing. These are planned as separate features. 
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
uv run python src/mandarin_tone_analyzer/pitch.py   # extract, clean, normalise F0
uv run python src/mandarin_tone_analyzer/plot.py    # contour figures
uv run python src/mandarin_tone_analyzer/creak.py   # creak summary and figure
```
Outputs: `data/processed/f0_EMMA_native_nonlex.csv` and `figures/`

Raw audio is not included, so to run the pipeline you need your own recording plus a checked TextGrid. 


## Project structure

```
mandarin-tone-analyzer/
    config/
        stimuli_nonlex.csv          # stimulus list (trial, tone code, pinyin)
    data/
        raw/                        # not included (private): audio, TextGrids, F0 tables 
        processed/                  # TextGrids and F0 tables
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
    pyproject.toml
    README.md
```


## Licence
Code: MIT (see `LICENSE`). Recordings are not included and not licensed for reuse.  

## References
Hirst, D. (2011). The analysis by synthesis of speech melody: from data to model. *Journal of speech Sciences*, 1.1(2011), 55-83. 

