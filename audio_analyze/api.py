from pathlib import Path
from typing import Union, Tuple
import librosa
import numpy as np
import torch

from .analyzing import DEFAULT_THRESHOLD_DB, evaluate_audio_quality, find_max_frequency
from .cuda_backend import (
    compute_mean_spec_cuda,
    compute_temporal_metrics_cuda,
    get_cuda_lib,
)
from .pytorch_backend import (
    compute_mean_spec_pytorch,
    compute_temporal_metrics_pytorch,
)

AudioInput = Union[str, Path, Tuple[np.ndarray, int]]
N_FFT = 2048
HOP_LENGTH = 512


def _prepare_stft(audio: AudioInput, device: torch.device) -> tuple[torch.Tensor, int]:
    """
    Učitava audio (iz fajla ili iz (y, sr) torke) i računa STFT magnitudu na zadatom uređaju.
    """
    if isinstance(audio, tuple):
        y, sr = audio
        y = np.asarray(y, dtype=np.float32)
        if y.ndim > 1:
            y = np.mean(y, axis=0)
    else:
        y, sr = librosa.load(str(audio), sr=None, mono=True)

    y_tensor = torch.from_numpy(y).to(device=device, dtype=torch.float32)
    hann = torch.hann_window(N_FFT, periodic=True, device=device)
    stft_complex = torch.stft(
        y_tensor,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        window=hann,
        return_complex=True,
    )
    mag_spec = torch.abs(stft_complex).contiguous()
    return mag_spec, int(sr)


def _select_execution_target() -> tuple[str, torch.device, object]:
    """
    Bira CUDA C++ kernele ako su dostupni; u suprotnom radi fallback na PyTorch.
    """
    cuda_lib = get_cuda_lib()
    if cuda_lib is not None:
        return "cuda", torch.device("cuda"), cuda_lib

    if torch.cuda.is_available():
        return "pytorch_cuda", torch.device("cuda"), None

    return "pytorch_cpu", torch.device("cpu"), None


def get_max_detected_frequency(
    audio: AudioInput, threshold_db: float = DEFAULT_THRESHOLD_DB
) -> float:
    """
    Vraća najvišu detektovanu frekvenciju (u Hz) iznad zadatog dB praga.
    Koristi CUDA C++ mean_spec_kernel kada je dostupan, uz automatski PyTorch fallback.
    """
    backend_name, device, cuda_lib = _select_execution_target()
    mag_spec, sr = _prepare_stft(audio, device)
    F, _ = mag_spec.shape

    if backend_name == "cuda":
        mean_spec = compute_mean_spec_cuda(cuda_lib, mag_spec)
        torch.cuda.synchronize()
    else:
        mean_spec = compute_mean_spec_pytorch(mag_spec)

    spec_db = mean_spec.cpu().numpy()
    spec_db = spec_db - np.max(spec_db)
    freqs = np.linspace(0.0, sr / 2.0, F)

    return find_max_frequency(spec_db, freqs, threshold_db=threshold_db)


def get_audio_quality(
    audio: AudioInput, threshold_db: float = DEFAULT_THRESHOLD_DB
) -> dict:
    """
    Izvršava kompletnu spektralnu i vremensku analizu pomoću oba kernela
    (mean_spec + temporal_metrics) i vraća strukturiran izveštaj o kvalitetu zvuka.
    """
    backend_name, device, cuda_lib = _select_execution_target()
    mag_spec, sr = _prepare_stft(audio, device)
    F, _ = mag_spec.shape
    df = float(sr / float(N_FFT))

    if backend_name == "cuda":
        mean_spec = compute_mean_spec_cuda(cuda_lib, mag_spec)
        rms_spec, cent_spec, flux_spec = compute_temporal_metrics_cuda(
            cuda_lib, mag_spec, df
        )
        torch.cuda.synchronize()
    else:
        mean_spec = compute_mean_spec_pytorch(mag_spec)
        rms_spec, cent_spec, flux_spec = compute_temporal_metrics_pytorch(
            mag_spec, df
        )

    spec_db = mean_spec.cpu().numpy()
    spec_db = spec_db - np.max(spec_db)
    freqs = np.linspace(0.0, sr / 2.0, F)

    max_freq_hz = find_max_frequency(spec_db, freqs, threshold_db=threshold_db)

    report = evaluate_audio_quality(
        max_freq_hz=max_freq_hz,
        sample_rate=sr,
        rms=rms_spec.cpu().numpy(),
        centroid=cent_spec.cpu().numpy(),
        flux=flux_spec.cpu().numpy(),
    )
    report["backend"] = backend_name
    return report
