#!/usr/bin/env python3
'''
Generate mel-spectrogram features for each stimulus audio file.

Workflow:
1. Read each wav file under stimuli/audio and sort by the trailing filename number.
2. Use librosa to convert audio to mono and resample it to TARGET_SR.
3. Compute an 80-dimensional mel power spectrogram with a 25 ms analysis window and 10 ms hop.
4. Adjust the frame count to round(audio_duration * 100) so the mel time axis aligns with existing 100 Hz stimulus features.
5. Save linear-power mel_power, dB-scale mel_db, computation parameters, the time axis, and mel-band center frequencies.

Input data:
- stimuli/audio/*.wav

Output data:
- stimuli/mel_spectrogram/block_<idx>.npz, containing mel_power, mel_db, times, mel_frequencies, and parameter metadata.
'''

import re
from pathlib import Path

import librosa
import numpy as np


# ========= Fixed configuration =========
# Derive the project root from the script location so the script can run from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
STIMULI_ROOT = PROJECT_ROOT / "stimuli"

AUDIO_DIR = STIMULI_ROOT / "audio"
OUTPUT_DIR = STIMULI_ROOT / "mel_spectrogram"

TARGET_SR = 16000
FRAME_RATE = 100
WINDOW_MS = 25
HOP_MS = 10
N_FFT = round(TARGET_SR * WINDOW_MS / 1000)
WIN_LENGTH = N_FFT
HOP_LENGTH = round(TARGET_SR * HOP_MS / 1000)
N_MELS = 80
FMIN = 0
FMAX = TARGET_SR / 2
POWER = 2.0
CENTER = True
DB_REF = 1.0
# ============================================


def numeric_key(path_obj):
    """Build a sort key from trailing filename digits so aud2 sorts before aud10."""
    match = re.search(r"(\d+)$", path_obj.stem)
    if match:
        return int(match.group(1))
    return path_obj.stem


def output_path_for_audio(wav_path):
    """
    Build the output path from the audio filename.

    Block audio such as aud1.wav is saved as block_1.npz; other wav files keep their original stem.
    """
    match = re.search(r"(\d+)$", wav_path.stem)
    if match:
        return OUTPUT_DIR / f"block_{int(match.group(1))}.npz"
    return OUTPUT_DIR / f"{wav_path.stem}.npz"


def expected_frame_count(duration):
    """
    Compute the target frame count on the 100 Hz time axis from the original audio duration.

    Using the original file duration reduces final-frame differences caused by resampling roundoff.
    """
    return int(round(duration * FRAME_RATE))


def match_frame_count(mel_power, target_frames):
    """
    Adjust the mel-spectrogram frame count to the target length.

    librosa defaults to center=True and pads both ends, so the frame count can exceed duration * frame_rate by one.
    To align directly with existing 100 Hz feature matrices, crop or pad only at the end.
    """
    current_frames = mel_power.shape[1]
    if current_frames == target_frames:
        return mel_power
    if current_frames > target_frames:
        return mel_power[:, :target_frames]
    return np.pad(mel_power, ((0, 0), (0, target_frames - current_frames)), mode="constant")


def compute_mel_spectrogram(wav_path):
    """
    Read one wav file and compute the mel power spectrogram plus the dB version.

    Args:
        wav_path: Input wav file path.

    Returns:
        mel_power: Mel power spectrogram with shape (N_MELS, n_frames).
        mel_db: dB-scale feature array with the same shape as mel_power.
        times: 100 Hz time point for each frame, in seconds.
        mel_frequencies: Center frequency of each mel band, in Hz.
        original_duration: Original wav file duration, in seconds.
    """
    audio, sr = librosa.load(wav_path, sr=TARGET_SR, mono=True)
    original_duration = librosa.get_duration(path=wav_path)

    mel_power = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window="hann",
        center=CENTER,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=POWER,
    )

    target_frames = expected_frame_count(original_duration)
    mel_power = match_frame_count(mel_power, target_frames)
    mel_power = np.nan_to_num(mel_power, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # ref=1.0 preserves absolute energy relationships across blocks; per-audio normalized plots can use ref=np.max.
    mel_db = librosa.power_to_db(mel_power, ref=DB_REF, top_db=None).astype(np.float32)
    times = (np.arange(target_frames, dtype=np.float32) / np.float32(FRAME_RATE))
    mel_frequencies = librosa.mel_frequencies(n_mels=N_MELS, fmin=FMIN, fmax=FMAX).astype(np.float32)

    return mel_power, mel_db, times, mel_frequencies, original_duration


def main():
    """Iterate over the audio directory, compute mel spectrograms, and save each file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_paths = sorted(AUDIO_DIR.glob("*.wav"), key=numeric_key)
    if not audio_paths:
        raise FileNotFoundError(f"No wav files found in {AUDIO_DIR}")

    for idx, wav_path in enumerate(audio_paths, 1):
        mel_power, mel_db, times, mel_frequencies, duration = compute_mel_spectrogram(wav_path)
        out_path = output_path_for_audio(wav_path)

        np.savez_compressed(
            out_path,
            mel_power=mel_power,
            mel_db=mel_db,
            times=times,
            mel_frequencies=mel_frequencies,
            sr=np.int32(TARGET_SR),
            frame_rate=np.int32(FRAME_RATE),
            n_fft=np.int32(N_FFT),
            win_length=np.int32(WIN_LENGTH),
            hop_length=np.int32(HOP_LENGTH),
            n_mels=np.int32(N_MELS),
            fmin=np.float32(FMIN),
            fmax=np.float32(FMAX),
            power=np.float32(POWER),
            center=np.bool_(CENTER),
            duration=np.float32(duration),
        )

        print(
            f"[{idx}/{len(audio_paths)}] {wav_path.name} -> {out_path.name}, "
            f"mel shape={mel_power.shape}",
            flush=True,
        )


if __name__ == "__main__":
    main()
