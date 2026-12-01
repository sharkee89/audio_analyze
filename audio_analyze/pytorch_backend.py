import torch


def compute_mean_spec_pytorch(mag_spec: torch.Tensor) -> torch.Tensor:
    mean_amp = torch.mean(mag_spec, dim=1)
    mean_db = 20.0 * torch.log10(torch.clamp(mean_amp, min=1e-10))
    return mean_db


def compute_temporal_metrics_pytorch(
    mag_spec: torch.Tensor, df: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    F, T = mag_spec.shape
    device = mag_spec.device
    dtype = mag_spec.dtype

    # 1. RMS energy by time interval
    rms = torch.sqrt(torch.mean(mag_spec * mag_spec, dim=0))

    # 2. Spectral Centroid (Hz)
    freqs = torch.arange(F, device=device, dtype=dtype).unsqueeze(1) * df
    sum_mag = torch.sum(mag_spec, dim=0)
    weighted_freq_sum = torch.sum(mag_spec * freqs, dim=0)
    centroid = weighted_freq_sum / torch.clamp(sum_mag, min=1e-10)

    # 3. Spectral Flux
    flux = torch.zeros(T, device=device, dtype=dtype)
    if T > 1:
        diff = torch.clamp(mag_spec[:, 1:] - mag_spec[:, :-1], min=0.0)
        flux[1:] = torch.sum(diff, dim=0)

    return rms, centroid, flux
