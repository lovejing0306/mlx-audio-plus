# Copyright © 2025 FunASR (original model implementation)
# Copyright © Anthony DePasquale (MLX port)
# Ported to MLX from https://github.com/modelscope/FunASR
# License: licenses/funasr.txt

"""
Audio preprocessing for Fun-ASR model.

Implements mel-filterbank feature extraction with Low Frame Rate (LFR) processing.
"""

import math
from typing import Union

import mlx.core as mx
import numpy as np

from mlx_audio.stt.utils import load_audio

# Audio hyperparameters for Fun-ASR
SAMPLE_RATE = 16000
N_FFT = 400  # 25ms window at 16kHz
HOP_LENGTH = 160  # 10ms hop
N_MELS = 80

# LFR (Low Frame Rate) parameters
LFR_M = 7  # Stack every 7 frames
LFR_N = 6  # Subsample by factor of 6


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _hz_to_mel(freq: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log1p(np.asarray(freq) / 700.0)


def _kaldi_mel_filterbank(
    sample_rate: int,
    padded_window_size: int,
    n_mels: int,
    low_freq: float = 20.0,
    high_freq: float = 0.0,
) -> np.ndarray:
    """Build Kaldi-compatible triangular mel filters for power spectra."""
    if high_freq <= 0:
        high_freq += sample_rate / 2

    num_fft_bins = padded_window_size // 2
    nyquist = 0.5 * sample_rate
    fft_bin_width = sample_rate / padded_window_size

    mel_low = _hz_to_mel(low_freq)
    mel_high = _hz_to_mel(high_freq)
    mel_points = np.linspace(mel_low, mel_high, n_mels + 2, dtype=np.float64)
    bins = _hz_to_mel(np.arange(num_fft_bins, dtype=np.float64) * fft_bin_width)

    filters = np.zeros((n_mels, num_fft_bins + 1), dtype=np.float32)
    for i in range(n_mels):
        left_mel, center_mel, right_mel = mel_points[i : i + 3]
        up_slope = (bins - left_mel) / (center_mel - left_mel)
        down_slope = (right_mel - bins) / (right_mel - center_mel)
        filters[i, :num_fft_bins] = np.maximum(0.0, np.minimum(up_slope, down_slope))

    if high_freq == nyquist:
        filters[:, num_fft_bins] = 0.0
    return filters


def _kaldi_fbank(
    audio: np.ndarray,
    n_mels: int = N_MELS,
    frame_length: int = N_FFT,
    frame_shift: int = HOP_LENGTH,
    sample_rate: int = SAMPLE_RATE,
    preemphasis_coefficient: float = 0.97,
    low_freq: float = 20.0,
) -> np.ndarray:
    """Compute log mel filterbanks matching torchaudio Kaldi defaults."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)

    audio = audio * float(1 << 15)
    if audio.shape[0] < frame_length:
        num_frames = 0
    else:
        num_frames = 1 + (audio.shape[0] - frame_length) // frame_shift

    if num_frames <= 0:
        return np.zeros((0, n_mels), dtype=np.float32)

    starts = np.arange(num_frames)[:, None] * frame_shift
    offsets = np.arange(frame_length)[None, :]
    frames = audio[starts + offsets].astype(np.float32, copy=True)

    frames -= frames.mean(axis=1, keepdims=True)
    if preemphasis_coefficient != 0.0:
        original_frames = frames.copy()
        frames[:, 1:] -= preemphasis_coefficient * original_frames[:, :-1]
        frames[:, 0] -= preemphasis_coefficient * original_frames[:, 0]

    frames *= np.hamming(frame_length).astype(np.float32)

    padded_window_size = _next_power_of_2(frame_length)
    spectrum = np.fft.rfft(frames, n=padded_window_size, axis=1)
    power_spectrum = np.abs(spectrum) ** 2

    filters = _kaldi_mel_filterbank(
        sample_rate=sample_rate,
        padded_window_size=padded_window_size,
        n_mels=n_mels,
        low_freq=low_freq,
    )
    mel_energies = power_spectrum @ filters.T
    return np.log(np.maximum(mel_energies, np.finfo(np.float32).eps)).astype(np.float32)


def log_mel_spectrogram(
    audio: Union[str, np.ndarray, mx.array],
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    sample_rate: int = SAMPLE_RATE,
) -> mx.array:
    """
    Compute Kaldi-compatible log-Mel filterbank features.

    Parameters
    ----------
    audio : Union[str, np.ndarray, mx.array]
        The path to audio or audio waveform array
    n_mels : int
        The number of Mel-frequency filters
    n_fft : int
        Frame length in samples
    hop_length : int
        Hop length for STFT
    sample_rate : int
        Sample rate of audio

    Returns
    -------
    mx.array, shape = (n_frames, n_mels)
        Log mel spectrogram features
    """
    if isinstance(audio, str):
        audio = load_audio(audio, sr=sample_rate)
    if not isinstance(audio, np.ndarray):
        audio = np.array(audio)

    return mx.array(
        _kaldi_fbank(
            audio,
            n_mels=n_mels,
            frame_length=n_fft,
            frame_shift=hop_length,
            sample_rate=sample_rate,
        )
    )


def apply_lfr(
    features: mx.array,
    lfr_m: int = LFR_M,
    lfr_n: int = LFR_N,
) -> mx.array:
    """
    Apply Low Frame Rate (LFR) processing to features.

    This stacks consecutive frames and subsamples to reduce the frame rate.
    Uses vectorized gather operations for efficiency.

    Parameters
    ----------
    features : mx.array, shape = (n_frames, n_mels)
        Input mel spectrogram features
    lfr_m : int
        Number of frames to stack (default: 7)
    lfr_n : int
        Subsampling factor (default: 6)

    Returns
    -------
    mx.array, shape = (ceil(n_frames / lfr_n), n_mels * lfr_m)
        LFR-processed features with stacked frames
    """
    T, n_mels = features.shape

    # Output length uses ceiling division
    T_lfr = int(math.ceil(T / lfr_n))

    # Left padding
    left_pad = (lfr_m - 1) // 2
    if left_pad > 0:
        left_padding = mx.broadcast_to(features[0:1], (left_pad, n_mels))
        features = mx.concatenate([left_padding, features], axis=0)

    # Right padding to ensure we have enough frames
    T_padded = features.shape[0]
    total_needed = (T_lfr - 1) * lfr_n + lfr_m
    if total_needed > T_padded:
        right_pad = total_needed - T_padded
        right_padding = mx.broadcast_to(features[-1:], (right_pad, n_mels))
        features = mx.concatenate([features, right_padding], axis=0)

    # Create indices for all output frames
    # Shape: (T_lfr, lfr_m)
    start_indices = mx.arange(T_lfr) * lfr_n
    offsets = mx.arange(lfr_m)
    # Broadcasting: (T_lfr, 1) + (lfr_m,) -> (T_lfr, lfr_m)
    indices = start_indices[:, None] + offsets[None, :]

    # Gather frames: features[indices] -> (T_lfr, lfr_m, n_mels)
    gathered = features[indices]

    # Reshape to (T_lfr, lfr_m * n_mels)
    return gathered.reshape(T_lfr, -1)


def apply_cmvn(
    features: mx.array,
    cmvn_mean: mx.array = None,
    cmvn_istd: mx.array = None,
) -> mx.array:
    """
    Apply Cepstral Mean and Variance Normalization (CMVN).

    Uses the formula: (features + mean) * istd
    where mean and istd come from precomputed statistics.

    If cmvn_mean and cmvn_istd are not provided, applies per-utterance
    normalization.

    Parameters
    ----------
    features : mx.array
        Input features
    cmvn_mean : mx.array, optional
        Additive shift (negative of mean)
    cmvn_istd : mx.array, optional
        Multiplicative scale (inverse std)

    Returns
    -------
    mx.array
        Normalized features
    """
    if cmvn_mean is None or cmvn_istd is None:
        # Per-utterance normalization
        mean = mx.mean(features, axis=0, keepdims=True)
        std = mx.std(features, axis=0, keepdims=True) + 1e-6
        return (features - mean) / std

    # Apply precomputed CMVN: (x + mean) * istd
    # Note: cmvn_mean is actually the negative mean (shift)
    return (features + cmvn_mean) * cmvn_istd


def preprocess_audio(
    audio: Union[str, np.ndarray, mx.array],
    n_mels: int = N_MELS,
    lfr_m: int = LFR_M,
    lfr_n: int = LFR_N,
    cmvn_mean: mx.array = None,
    cmvn_istd: mx.array = None,
    apply_normalization: bool = False,
) -> mx.array:
    """
    Full audio preprocessing pipeline for Fun-ASR.

    1. Compute log mel spectrogram
    2. Apply LFR (frame stacking and subsampling)
    3. Optionally apply CMVN

    Parameters
    ----------
    audio : Union[str, np.ndarray, mx.array]
        Input audio (path or waveform)
    n_mels : int
        Number of mel bins
    lfr_m : int
        LFR frame stacking count
    lfr_n : int
        LFR subsampling factor
    cmvn_mean : mx.array, optional
        Precomputed CMVN mean shift
    cmvn_istd : mx.array, optional
        Precomputed CMVN inverse std
    apply_normalization : bool
        Whether to apply CMVN normalization

    Returns
    -------
    mx.array, shape = (ceil(time / lfr_n), n_mels * lfr_m)
        Preprocessed audio features ready for the encoder
    """
    # Compute log mel spectrogram
    mel_features = log_mel_spectrogram(audio, n_mels=n_mels)

    # Apply LFR processing
    lfr_features = apply_lfr(mel_features, lfr_m=lfr_m, lfr_n=lfr_n)

    # Apply normalization
    if apply_normalization:
        lfr_features = apply_cmvn(lfr_features, cmvn_mean, cmvn_istd)

    return lfr_features


def compute_feature_lengths(
    audio_lengths: mx.array,
    hop_length: int = HOP_LENGTH,
    lfr_n: int = LFR_N,
) -> mx.array:
    """
    Compute output feature lengths after preprocessing.

    Parameters
    ----------
    audio_lengths : mx.array
        Lengths of input audio in samples
    hop_length : int
        Hop length for STFT
    lfr_n : int
        LFR subsampling factor

    Returns
    -------
    mx.array
        Output feature lengths
    """
    # Frames after STFT
    n_frames = audio_lengths // hop_length

    # Frames after LFR (ceiling division)
    out_len = (n_frames + lfr_n - 1) // lfr_n

    return out_len.astype(mx.int32)
