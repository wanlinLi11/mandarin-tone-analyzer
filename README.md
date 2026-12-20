# Mandarin Tone Analyzer 

[![CI](https://github.com/wanlinLi11/mandarin-tone-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/wanlinLi11/mandarin-tone-analyzer/actions/workflows/ci.yml)

A reproducible Python + Praat pipeline that measures Mandarin Chinese tone contours (F0) and creak from recorded speech. 


## What this project does
This project takes audio recordings of Mandarin syllables and produces cleaned, speaker-normalised pitch contours for each lexical tone. 
It uses automatic segmentation, pitch extraction with error filtering, and semitone normalisation, and it measures creak as a separate cue for Tone 3. 
It is a single-speaker case study (the author, a native speaker) using nonsense syllables (la, ma) in all tone combinations. 
The pipeline is speaker-independent, so other voices, learners or TTS output can be added without code changes. 
It also scores learner-style productions against the native reference and compares explainable F0 features with a self-supervised speech model (Chinese HuBERT).
On top of the measurements, a rule-based judge gives teacher-style feedback per syllable: a tip only when a tone is at risk of being heard as another tone (see "How the feedback judges each tone"). 
A one-command learner check (`tone-analyzer check`) prints the tips, a 0-100 score and saves a picture of the learner's pitch over the model voice (see "Try it" below). 


## Try it: check one recording 
A learner records one word (here *lámà*, rising then falling) and runs: 

```bash
uv run tone-analyzer check my_recording.wav -- word la2ma4
```

The word is typed in pinyin with tone numbers (1-4, 5 = neutral tone), one or two syllables. The command prints teacher-style tips, a score, and saves a picture next to the recording. Example for a word said too flat: 

```text
💪 lámà: Good effort! Let's polish this word together. 
🎯 First sound: Let's practise this one: Your voice doesn't go up enough yet, so it sounds too flat and may be heard as a different word. Let your voice rise clearly, like asking 'what?'.
🎯 Second sound: Let's practise this one: ...

Your score for this word: 23 / 100 

Picture of your pitch saved to: my_recording_pitch.png
```

![Learner pitch curve over the model voice, both syllables shaded as practise this sound](docs/figures/check_example_flat_la2ma4.png)

The orange line is the learner, the grey line and band are the model voice (average and usual range of the native recordings). 
Each curve is centred on its own mean, so a higher or lower voice does not count, only the shape.
Red shading marks the sounds that got a tip. 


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


## How the feedback judges each tone

The goal is **intelligibility, not nativelikeness** (Munro & Derwing): a tip is only given when a tone is at risk of being heard as another tone. 

Pitch is measured in semitones (st) relative to the speaker's reference pitch. Each learner syllable is compared with the native recording **for the same tone combination and position**, because neighbouring tones change a tone's shape (Xu, 1997).

[ref] = taken from published work, [own] = my own design choice. 

| Tone | What is measured | When a tip is given | Basis | 
| --- | --- | --- | --- |
| T1 | Late height (mean of points 6-10) and late slope (point 10 - point 6) | Mild tip if >= 3 st lower, or falling >= 3 st more than native | late target: Xu & Wang 2001 [ref]; 3 st: 't Hart 1981 [ref]; measures [own] |
| T2 - rise | Rise from the valley to the highest point, including points 2-5 of the next syllable | Strong < 1 st, mild < half the native rise | Peak delay: Xu 2001 [ref]; cut-offs [own] |
| T2 - dips like T3 | Valley depth and turning point | Deeper than native 25th percentile **and** later than native 75th | Depth + timing: Shen & Lin 1991, Moore & Jongman 1997 [ref]; lines [own] | 
| T2 - no dip, like T1 | Valley depth and turning point | Higher than native 90th percentile **and** earlier than native 10th | Same [ref]; lines [own] | 
| T3 + T3 (first) | Judged like a T2 rise (tone sandhi) | As T2 rise | Xu 1997 [ref] |
| Half T3 (first, before other tones) | How low the valley goes | Strong < 1 st, mild < half native | Low target: Huang 2020 [ref]; cut-offs [own] |
| Full T3 (second / single) | Lowest of the 10 points | Mild < half of native depth (-7.9 st); strong < 1 st | Depth: Shen & Lin 1991 [ref]; fixed native value because native curves are creaky (Kuang, 2017) [own] | 
| T4 | Fall from the peak to the lowest point after it | Strong < 1 st, mild < half the native fall | [own] |
| T5 | No pitch tip; only a mild tip if much too long | - | Pitch mostly follows the previous tone: Chen & Xu 2006 [ref] | 

Tips are written like a teacher would say them, with no tone numbers (for example "Your voice stays high from the start, so it may be heard as a different word. Start a little lower, then let it rise, like asking 'what?'"). 

### Evaluation on the errors set (one speaker)

| Tone | Errors caught | False tips on correct syllables | 
| --- | --- | --- | 
| T1 | 0 / 1 | 1 / 37 |
| T2 | 14 / 20 (70%) | 2 / 18 |
| T3 | 5 / 10 (50%) | 1 / 24 |
| T4 | 18 / 25 (72%) | 3 / 9 |
| T5 | no errors | 0 / 11 |

**Read with care:**
- The rules and their cut-offs were designed while looking at this same errors set, so these numbers are optimistic. A fresh recording set is needed for a fair test. 
- Only one speaker (native reference and deliberate errors by the same person).
- A first T3 in T3+T3 said without sandhi is counted as an error category of its own: it sounds non-standard, but is usually still understood. 
- Known gaps: single-syllable T2 has no valley measure yet; T1 said as a rise is not checked; T4 said as neutral tone is caught 3 / 8; one T2 token is likely a pitch-tracking error. 

### Word score
Each word gets a score from 0 to 100, shown under the tips: 

```text
score = 0.8 x tips part + 0.2 x shape part
```

- **Tips part:** each sound gets 100 (no tip), 60 (mild tip, "Almost there!") or 20 (clear tip, "Let's practise this one"); the word gets the average. A sound that could not be measured (🎧) is left out.
- **Shape part:** the typical distance (RMSE, semitones) between the learner curve and the model voice, both centred as in the picture. 100 points up to 1.4 st, 0 points from 4.4 st, a straight line in between. 1.4 st is the distance that 90% of native words stay within when each is compared with the average of the other native repetitions (`scripts/check_native_shape.py`); 4.4 st adds the 3 st step from 't Hart (1981), also used in the T1 rule. 
- If one part is missing (no usable native curve for that word, or no sound measured), the score uses the other part alone. 

The weights (0.8 / 0.2) and the points (100 / 60 / 20) are own choices, not taken from the literature. The shape scale comes from native data only and was not tuned on the errors set. 

**Evaluation on the errors set** (words with at least one wrong sound, including missing third-tone sandhi, vs fully correct words; AUC: 0.5 = chance, 1.0 = perfect separation): 

| | correct words | wrong words | AUC | words | 
| --- | --- | --- | --- | --- |
| **Word score** | 90.4 | 65.1 | **0.84** | 85 (42 wrong) | 
| Tips part only | 90.7 | 63.8 | 0.83 | 85 | 
| Shape part only | 89.5 | 73.5 | 0.75 | 76 | 

Almost all of the separation comes from the tips. The shape part separates words on its own but adds little on top. It mainly makes the score less coarse than three levels. As with the tip evaluation, the tip rules were designed on this same errors set, so these numbers are optimistic. A fresh test set is future work. 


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
- **Single features are weak:** shape 0.63, duration 0.53, timing 0.57 on their own. 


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
- **Automatic syllable split in the learner command.** `tone-analyzer check` splits the word into syllables automatically (no hand check in Praat), and the split is within 50 ms only about 64% of the time. A wrong split can move pitch from one syllable into the other and give a misleading tip: for the flat test word, the second syllable got a "drops a bit late" tip with the automatic split, but the correct "does not go down enough" tip with the hand-checked TextGrid. A forced aligner (e.g. MFA) is future work.
- **Pitch-tracking glitches in the picture.** Short jumps can appear where the voice starts or where one syllable joins the next (e.g. *la* to *ma*), and the last points of a word can be flat when the voice becomes creaky and missing points are filled in. The tip rules mostly ignore these, but the picture shows them. 
- **Model voice = one native speaker** (the author). The score and picture compare learners with this one voice, and the default reference files are read from `data/processed/`, so the command must be run from the project folder. 
- **Missing native syllables.** For some tone combinations, no native repetition of one syllable was usable (often a creaky final third tone). Then there is no grey line for that syllable, and the score uses the tips part alone. 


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

**4. Check one learner recording** (needs the native files from step 1)
```bash
# learner command: one recording, one word -> tips, score and picture
uv run tone-analyzer check data/raw/test_la2ma4_good.wav -- word la2ma4 
```

Outputs: F0 and alignment tables in `data/processed/`, figures in `figures/` and `docs/figures/`, and AUC results printed to the terminal. 

Raw audio is not included, so to run the pipeline you need your own recording plus a checked TextGrid. 


## Project structure

```
mandarin-tone-analyzer/
    config/
        stimuli_nonlex.csv          # stimulus list (trial, tone code, pinyin)
        stimuli_errors.csv          # learner-style set with perceptual labels
        stimuli_la2ma4.csv          # one-word stimulus list for quick tests
    data/                           # not included (private): audio, TextGrids, F0 tables 
    docs/
        annotation_guidelines.md    # labelling rules and decisions 
        figures/                    # figures shown in this README
    src/mandarin_tone_analyzer/
        __init__.py                 # marks the folder as a Python package
        cli.py                      # `tone-analyzer check`: the learner command
        word.py                     # typed word (la2ma4) -> tone code and pinyin
        stimuli.py                  # load stimulus list
        segment.py                  # automatic segmentation
        pitch.py                    # F0 extraction, cleaning, semitones
        plot.py                     # contour figures, learner vs model voice picture 
        creak.py                    # creak proxy
        features.py                 # syllable duration and boundary position
        alignment.py                # F0 turning points and tonal alignment 
        scoring.py                  # z-scores, native reference, features, evaluation
        feedback.py                 # teacher-style tips (tone rules)
        score.py                    # word score (tips part + shape part)
        analyze.py                  # learner recording -> scored table -> report
        embeddings.py               # Chinese HuBERT embeddings (benchmark)
    tests/                          # pytest unit tests
    scripts/
        evaluate_feedback.py        # tips and word score on the errors set
        check_native_shape.py       # native curve spread (sets the shape scale)
    pyproject.toml
    README.md
    LICENSE
```

## Licence
Code: MIT (see `LICENSE`). Recordings are not included and not licensed for reuse.  


## References
Chen, Y., & Xu, Y. (2006). Production of weak elements in speech–evidence from f₀ patterns of neutral tone in Standard Chinese. *Phonetica*, 63(1), 47-75.

’t Hart, J. (1981). Differential sensitivity to pitch distance, particularly in speech. *The Journal of the Acoustical Society of America*, 69(3), 811-821.

Hirst, D. (2011). The analysis by synthesis of speech melody: from data to models. *Journal of Speech Sciences*, 1(1), 55-83. 

Hsu, W.-N., Bolte, B., Tsai, Y.-H. H., Lakhotia, K., Salakhutdinov, R., & Mohamed, A. (2021). HuBERT: Self-supervised speech representation learning by masked prediction of hidden units. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 29, 3451-3460. 

Huang, Y. (2020). Different attributes of creaky voice distinctly affect Mandarin tonal perception. *The Journal of the Acoustical Society of America*, 147(3), 1441-1458.

Kuang, J. (2017). Covariation between voice quality and pitch: Revisiting the case of Mandarin creaky voice. *The Journal of the Acoustical Society of America*, 142(3), 1693-1706.

Moore, C. B., & Jongman, A. (1997). Speaker normalization in the perception of Mandarin Chinese tones. *The Journal of the Acoustical Society of America*, 102(3), 1864-1877.

Munro, M. J., & Derwing, T. M. (1995). Foreign accent, comprehensibility, and intelligibility in the speech of second language learners. *Language Learning*, 45(1), 73-97.

Rose, P. (1987). Considerations in the normalisation of the fundamental frequency of linguistic tone. *Speech Communication*, 6(4), 343-352.

Shen, X. S., & Lin, M. (1991). A perceptual study of Mandarin tones 2 and 3. *Language and Speech*, 34(2), 145-156.

Xu, Y. (1997). Contextual tonal variations in Mandarin. *Journal of Phonetics*, 25, 61-83.

Xu, Y. (1998). Consistency of tone-syllable alignment across different syllable structures and speaking rates. *Phonetica*, 55(4), 179-203.

Xu, Y. (2001). Fundamental frequency peak delay in Mandarin. *Phonetica*, 58(1-2), 26-52.

Xu, Y. (2013). ProsodyPro: A tool for large-scale systematic prosody analysis. *Proceedings of Tools and Resources for the Analysis of Speech Prosody (TRASP 2013)*, Aix-en-Provence, France, 7-10.

Xu, Y., & Wang, Q. E. (2001). Pitch targets and their realization: Evidence from Mandarin Chinese. *Speech Communication*, 33(4), 319-337.

