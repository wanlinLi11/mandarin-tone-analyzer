import numpy as np
import pandas as pd
import parselmouth
import torch
from transformers import HubertModel, Wav2Vec2FeatureExtractor

MODEL = "TencentGameMate/chinese-hubert-base"
LAYER = 9  # middle layers carry the most prosody/tone information
SR = 16000  # HuBert was trained on 16kHz audio
N_PARTS = 3  # beginning/middle/end, so the rise-fall dircetion is kept (own choice)


def load_model():
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL)
    model = HubertModel.from_pretrained(MODEL)
    model.eval()  # inference mode: no training behaviour
    return extractor, model


def embed_syllable(sound, start, end, extractor, model):
    # layer-9 frames, split into N_PARTS time chunks, averaged per chunk, then joined
    audio = sound.extract_part(from_time=start, to_time=end).values[0]
    inputs = extractor(audio, sampling_rate=SR, return_tensors="pt")
    with torch.no_grad():  # no gradients needed, so faster and less memory
        outputs = model(**inputs, output_hidden_states=True)
    frames = outputs.hidden_states[LAYER][0].numpy()  # (n_frames, 768)

    if len(frames) < N_PARTS:  # very short syllables, repeat frames so no chunk is empty
        frames = np.repeat(frames, N_PARTS, axis=0)
    chunks = np.array_split(frames, N_PARTS)
    return np.concatenate([c.mean(axis=0) for c in chunks])  # 3 x 768 = 2304 numbers


def embed_all(wav_path, f0_csv):
    # one row per syllable: the start time as ID + 768 HuBert numbers (h_0, ..., h_767)
    sound = parselmouth.Sound(wav_path).convert_to_mono().resample(SR)
    f0 = pd.read_csv(f0_csv)
    extractor, model = load_model()
    vectors = [
        embed_syllable(sound, s, e, extractor, model) for s, e in zip(f0["start"], f0["end"])
    ]
    emb = pd.DataFrame(vectors, columns=[f"h_{i}" for i in range(len(vectors[0]))])
    emb.insert(0, "start", f0["start"].to_numpy())
    return emb


if __name__ == "__main__":
    emb = embed_all("data/raw/EMMA_errors_nonlex.wav", "data/processed/f0_EMMA_errors_nonlex.csv")
    emb.to_csv("data/processed/hubert_EMMA_errors_nonlex.csv", index=False)
    emb.to_csv("data/processed/hubert3_EMMA_errors_nonlex.csv", index=False)
    print(emb.shape)
