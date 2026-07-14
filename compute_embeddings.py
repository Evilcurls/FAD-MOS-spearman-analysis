"""
compute_embeddings.py
=====================
Extract wav2vec2-base embeddings for BVCC and VCTK audio files.
- BVCC: all utterances (3382 files, already 16kHz)
- VCTK: sample up to 20 utterances per speaker (48kHz → resample to 16kHz)
Results cached to output/embeddings/
"""

import os
import json
import random
import numpy as np
import torch
import torchaudio
from pathlib import Path
from tqdm import tqdm
from transformers import Wav2Vec2Model, Wav2Vec2Processor

# ─── Config ──────────────────────────────────────────────────────────────────

BVCC_WAV_DIR = Path("data/bvcc/main/DATA/wav")
VCTK_WAV_DIR = Path("data/VCTK-Corpus/VCTK-Corpus/wav48")
OUTPUT_DIR = Path("output/embeddings")
VCTK_SAMPLES_PER_SPEAKER = 20
TARGET_SR = 16000
MODEL_NAME = "facebook/wav2vec2-base"
BATCH_SIZE = 16  # number of files processed before saving progress
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def load_model(device):
    """Load wav2vec2-base model and processor."""
    print(f"[INFO] Loading {MODEL_NAME} on {device}...")
    processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
    model = Wav2Vec2Model.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    return processor, model


import soundfile as sf

def load_audio(filepath, target_sr=TARGET_SR):
    """Load audio file and resample to target sample rate."""
    waveform_np, sr = sf.read(str(filepath), dtype="float32")
    # Convert to mono if stereo
    if len(waveform_np.shape) > 1:
        waveform_np = waveform_np.mean(axis=1)
    
    waveform = torch.from_numpy(waveform_np).unsqueeze(0)
    
    # Resample if necessary
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
    return waveform.squeeze(0)  # (num_samples,)


@torch.no_grad()
def extract_embedding(waveform, processor, model, device):
    """Extract wav2vec2 embedding (mean-pooled hidden states) for a single waveform."""
    inputs = processor(
        waveform.numpy(),
        sampling_rate=TARGET_SR,
        return_tensors="pt",
        padding=True,
    )
    input_values = inputs.input_values.to(device)
    outputs = model(input_values)
    # Mean pool over time dimension → (768,)
    hidden_states = outputs.last_hidden_state  # (1, T, 768)
    embedding = hidden_states.mean(dim=1).squeeze(0).cpu().numpy()  # (768,)
    return embedding


def collect_bvcc_files():
    """Collect all BVCC wav files."""
    wav_files = sorted(BVCC_WAV_DIR.glob("*.wav"))
    print(f"[INFO] Found {len(wav_files)} BVCC audio files")
    return wav_files


def collect_vctk_files():
    """Collect VCTK wav files with sampling (max N per speaker)."""
    speaker_dirs = sorted([d for d in VCTK_WAV_DIR.iterdir() if d.is_dir()])
    all_files = []
    for spk_dir in speaker_dirs:
        wav_files = sorted(spk_dir.glob("*.wav"))
        if len(wav_files) > VCTK_SAMPLES_PER_SPEAKER:
            wav_files = random.sample(wav_files, VCTK_SAMPLES_PER_SPEAKER)
        all_files.extend(wav_files)
    print(f"[INFO] Selected {len(all_files)} VCTK audio files from {len(speaker_dirs)} speakers "
          f"(max {VCTK_SAMPLES_PER_SPEAKER}/speaker)")
    return all_files


def extract_all(wav_files, processor, model, device, desc="Extracting"):
    """Extract embeddings for a list of wav files. Returns dict: filename → embedding."""
    embeddings = {}
    failed = []
    for fpath in tqdm(wav_files, desc=desc):
        try:
            waveform = load_audio(fpath)
            # Skip very short audio (< 0.1s)
            if waveform.shape[0] < TARGET_SR * 0.1:
                failed.append(str(fpath.name))
                continue
            emb = extract_embedding(waveform, processor, model, device)
            embeddings[fpath.name] = emb
        except Exception as e:
            failed.append(str(fpath.name))
            print(f"[WARN] Failed to process {fpath.name}: {e}")
    if failed:
        print(f"[WARN] {len(failed)} files failed: {failed[:5]}...")
    return embeddings


def save_embeddings(embeddings, output_path):
    """Save embeddings dict as npz file."""
    names = list(embeddings.keys())
    vectors = np.array([embeddings[n] for n in names])
    np.savez(str(output_path), names=names, vectors=vectors)
    print(f"[INFO] Saved {len(names)} embeddings to {output_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    if device.type == "cuda":
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}, "
              f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    processor, model = load_model(device)

    # ─── BVCC Embeddings ──────────────────────────────────────────────────
    bvcc_output = OUTPUT_DIR / "bvcc_embeddings.npz"
    if bvcc_output.exists():
        print(f"[INFO] BVCC embeddings already cached at {bvcc_output}, skipping.")
    else:
        print("\n[STEP 1/2] Extracting BVCC embeddings...")
        bvcc_files = collect_bvcc_files()
        bvcc_embeddings = extract_all(bvcc_files, processor, model, device, desc="BVCC")
        save_embeddings(bvcc_embeddings, bvcc_output)

    # ─── VCTK Embeddings ──────────────────────────────────────────────────
    vctk_output = OUTPUT_DIR / "vctk_embeddings.npz"
    if vctk_output.exists():
        print(f"[INFO] VCTK embeddings already cached at {vctk_output}, skipping.")
    else:
        print("\n[STEP 2/2] Extracting VCTK embeddings...")
        vctk_files = collect_vctk_files()
        vctk_embeddings = extract_all(vctk_files, processor, model, device, desc="VCTK")
        save_embeddings(vctk_embeddings, vctk_output)

    print("\n[DONE] All embeddings extracted successfully.")


if __name__ == "__main__":
    main()
