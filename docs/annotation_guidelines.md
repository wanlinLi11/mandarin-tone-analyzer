# Annotation guidelines

## Tier 1: token
_ Boundaries at onset/offset of the Praat pitch track (±20 ms),
    checked against the first/last regular cycle in the waveform. 
_ Breathy or noisy tails are excluded.
_ Label = tone code from congif/stimuli_nonlex.csv.

## Tier 2: syllable (made by duplicating the Tier 1 after checking)
_ Disyllables: one boundary at the start of /m/, where jagged /a/ cycles
    change to smaller, smooth nasal cycles (lip closure). 
_ Labels: la/ma

## Corrections
_ Trial 100: planned T2, produced T3, relabelled in TextGrid and CSV.

## Pitch extraction 
_ Two-pass method: pass 1 at 50-500 Hz; pass 2 at
    0.75*Q1 - 1.5*Q3 of pass1 F0 (this speker: 132-339 Hz)
_ Jumpe filter: points > 5 semitones from the syllable median set to missing
_ Syllables with > 3 of 10 points missing are excluded.
_ Limition: full t3 is often creaky; only 24% of T3 syllable usable. 