#!/usr/bin/env python3
'''
Generate broadband envelope, envelope-peak, and rate-peak features from audio blocks.

Workflow:
1. Read stimuli/audio/aud*.wav and sort by the trailing filename number to match experimental block order.
2. Load the precomputed COCHBA cochlear filter bank from spectrum_cochba.json.
3. Convert each audio file to mono float64 and resample it to TARGET_SR required by the auditory model.
4. Compute the auditory spectrogram with the cochlear filter bank, then average across bands for a broadband envelope.
5. Resample the broadband envelope to 100 Hz and extract sparse envelope_peak and rate_peak features.
6. Save one npz file per block for downstream Eelbrain NDVar construction.

Input data:
- stimuli/audio/aud*.wav
- code/stimuli_generation/spectrum_cochba.json

Output data:
- stimuli/envelope_envPeak_ratePeak/block_<idx>.npz, containing env, envelope_peak, rate_peak, and fs.
'''

import json
import re
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks, lfilter, resample


# ========= Fixed configuration =========
# Derive the project root from the script location so the script can run from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
STIMULI_ROOT = PROJECT_ROOT / "stimuli"

AUDIO_DIR = STIMULI_ROOT / "audio"
OUTPUT_DIR = STIMULI_ROOT / "envelope_envPeak_ratePeak"

# Cochlear filter coefficients live in the same directory as this script.
COCHBA_PATH = PROJECT_ROOT / "code" / "utils" / "spectrum_cochba.json"

TARGET_SR = 16000
SPECTROGRAM_PARAMS = [5, 8, 0]
RAW_ENVELOPE_FS = TARGET_SR / (SPECTROGRAM_PARAMS[0] * (2 ** (4 + SPECTROGRAM_PARAMS[2])))
ACOUSTIC_FEATURE_FS = 100
# ============================================


def numeric_key(path_obj):
    """Build a sort key from trailing filename digits so aud2 sorts before aud10."""
    match = re.search(r"(\d+)$", path_obj.stem)
    if match:
        return int(match.group(1))
    return path_obj.stem


def to_mono_float(audio):
    """
    Convert a raw WAV array to a one-dimensional mono float64 signal.

    Args:
        audio: Audio array returned by wavfile.read; can be mono/multichannel and integer/float encoded.

    Returns:
        One-dimensional float64 array; integer PCM is normalized by dtype range to roughly [-1, 1].
    """
    if audio.ndim > 1:
        audio = audio[:, 0]
    audio = np.squeeze(audio)

    if np.issubdtype(audio.dtype, np.integer):
        dtype_info = np.iinfo(audio.dtype)
        # Normalize by the largest representable magnitude to support signed and unsigned PCM.
        scale = max(abs(dtype_info.min), dtype_info.max)
        audio = audio.astype(np.float64) / float(scale)
    else:
        audio = audio.astype(np.float64)

    return audio


def resample_to_target_sr(audio, orig_sr, target_sr):
    """Resample a one-dimensional audio signal from the original rate to the target rate."""
    if orig_sr == target_sr:
        return audio
    target_len = round(len(audio) * target_sr / orig_sr)
    return resample(audio, num=target_len)


def compute_auditory_spectrogram(input_chunk, cochba, params):
    """
    Compute an auditory spectrogram with the COCHBA cochlear filter bank.

    Args:
        input_chunk: One-dimensional audio signal sampled at TARGET_SR.
        cochba: COCHBA filter-bank object array.
        params: [frame_len, time_const, shift], controlling frame length, time constant, and octave shift.

    Returns:
        Auditory spectrogram with shape (n_frames, n_bands).
    """
    input_chunk = np.asarray(input_chunk, dtype=np.float64).copy()
    if input_chunk.size == 0:
        return np.zeros((0, cochba.shape[1] - 1), dtype=np.float64)

    column_num = cochba.shape[1]
    input_len = len(input_chunk)

    shift = 2 ** (4 + params[2])
    # alpha is the pole of the first-order leaky integrator; values closer to 1 mean slower temporal smoothing.
    alpha = np.exp(-1.0 / (params[1] * shift))
    frame_len = round(params[0] * shift)
    n_frames = int(np.ceil(input_len / frame_len))

    # Preserve the endpoint convention from the original auditory model.
    input_chunk[-1] = 0
    spectrogram = np.zeros((n_frames, column_num - 1), dtype=np.float64)
    previous_filtered = None

    # Iterate from high to low frequency so adjacent filter-output differences form band energy.
    for column_idx in range(column_num - 1, -1, -1):
        filter_order = int(cochba[0, column_idx][0])
        b_coeff = [item[0] for item in cochba[1:filter_order + 2, column_idx]]
        a_coeff = [item[1] for item in cochba[1:filter_order + 2, column_idx]]

        filtered = lfilter(b_coeff, a_coeff, input_chunk)

        if column_idx != column_num - 1:
            # Half-wave rectify adjacent-channel differences to mimic lateral inhibition and sharpen selectivity.
            positive_diff = np.maximum(filtered - previous_filtered, 0)
            integrated = lfilter(np.array([1.0]), np.array([1.0, -alpha]), positive_diff)
            frame_index = np.minimum(np.arange(1, n_frames + 1) * frame_len - 1, input_len - 1)
            spectrogram[:, column_idx] = integrated[frame_index]

        previous_filtered = filtered

    return spectrogram


def discrete_envelope(envelope, fs):
    """
    Extract sparse envelope_peak and rate_peak features from a continuous envelope.

    Args:
        envelope: One-dimensional broadband envelope.
        fs: Envelope sampling frequency in Hz.

    Returns:
        envelope_peak and rate_peak arrays with the same length as the input envelope.
    """
    envelope = np.asarray(envelope, dtype=np.float64).reshape(-1)

    envelope_peak_index, _ = find_peaks(envelope)

    envelope_rate = np.gradient(envelope, 1 / fs)

    # rate_peak represents rising edges only, so negative rates are zeroed.
    envelope_rate[envelope_rate < 0] = 0

    rate_peak_index, _ = find_peaks(envelope_rate)

    envelope_peak = np.zeros(envelope.size, dtype=np.float64)
    envelope_peak[envelope_peak_index] = envelope[envelope_peak_index]

    rate_peak = np.zeros(envelope.size, dtype=np.float64)
    rate_peak[rate_peak_index] = envelope_rate[rate_peak_index]

    return envelope_peak.astype(np.float32), rate_peak.astype(np.float32)


def main():
    """Read audio, compute the three acoustic features, and save one file per block."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_paths = sorted(AUDIO_DIR.glob("aud*.wav"), key=numeric_key)
    total_blocks = len(audio_paths)
    # [real, imag] coefficient pairs in the COCHBA JSON need to be loaded as an object array.
    with COCHBA_PATH.open("r", encoding="utf-8") as f:
        cochba = np.array(json.load(f), dtype=object)

    for idx, wav_path in enumerate(audio_paths, 1):
        orig_sr, raw_audio = wavfile.read(wav_path)
        audio = to_mono_float(raw_audio)
        audio_16k = resample_to_target_sr(audio, orig_sr, TARGET_SR)

        spectrogram = compute_auditory_spectrogram(audio_16k, cochba, SPECTROGRAM_PARAMS)
        # The broadband envelope is the energy magnitude averaged across all bands.
        broad_raw = np.mean(spectrogram, axis=1, keepdims=False)
        broad_raw = np.abs(broad_raw)

        if ACOUSTIC_FEATURE_FS != RAW_ENVELOPE_FS:
            feature_len = int(round(len(broad_raw) / RAW_ENVELOPE_FS * ACOUSTIC_FEATURE_FS))
            broad = resample(broad_raw, num=feature_len)
        else:
            broad = broad_raw.copy()

        # Clean non-finite values before saving and use float32 to reduce npz size.
        broad = np.nan_to_num(broad, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        envelope_peak, rate_peak = discrete_envelope(broad, ACOUSTIC_FEATURE_FS)

        out_path = OUTPUT_DIR / f"block_{idx}.npz"
        np.savez_compressed(
            out_path,
            env=broad,
            envelope_peak=envelope_peak,
            rate_peak=rate_peak,
            fs=np.float32(ACOUSTIC_FEATURE_FS),
        )
        print(f"[{idx}/{total_blocks}] finished {wav_path.name} -> {out_path.name}", flush=True)

if __name__ == "__main__":
    main()
