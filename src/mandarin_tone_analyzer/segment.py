import parselmouth
from parselmouth.praat import call
from mandarin_tone_analyzer.stimuli import load_stimuli 

def auto_segment(wav_path, stimuli, out_path, 
                 silence_db=-25, min_silence=0.3, min_sound=0.1):
    snd = parselmouth.Sound(wav_path)
    tg = call(snd, "To TextGrid (silences)", 100, 0.0, silence_db, min_silence, min_sound, "", "token")
    n = call(tg, "Get number of intervals", 1)
    tokens = [ i for i in range(1, n+1)
              if call(tg, "Get label of interval", 1, i) == "token"
    ]
    print(f"Found {len(tokens)} tokens, expected {len(stimuli)}")

    if len(tokens) != len(stimuli):
        raise ValueError("Token count mismatch: adjust silence settings")

    for interval, label in zip(tokens, stimuli["tone_code"]):
        call(tg, "Set interval text", 1, interval, label)
    
    call(tg, "Save as text file", out_path)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    stimuli = load_stimuli("config/stimuli_nonlex.csv")
    auto_segment("data/raw/EMMA_native_nonlex.wav", stimuli, "data/processed/EMMA_native_nonlex.TextGrid")


  




