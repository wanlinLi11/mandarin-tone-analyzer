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

## Limitations
## How to run
## Project structure
## Licence 
## References
Hirst, D. (2011). The analysis by synthesis of speech melody: from data to model. *Journal of speech Sciences*, 1.1(2011), 55-83. 

