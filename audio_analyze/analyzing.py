import numpy as np

DEFAULT_THRESHOLD_DB = -85.0


def find_max_frequency(
    spec_db: np.ndarray, freqs: np.ndarray, threshold_db: float = DEFAULT_THRESHOLD_DB
) -> float:
    """
    Pronalazi najvišu frekvenciju (Hz) gde najmanje 3 uzastopna frekvencijska
    bina prelaze zadati energetski prag u dB (detekcija MP3/lossy cutoff-a).
    """
    if len(spec_db) < 3:
        return 0.0

    above = spec_db > threshold_db
    consecutive_3 = above[:-2] & above[1:-1] & above[2:]
    valid_indices = np.where(consecutive_3)[0]
    return float(freqs[valid_indices[-1] + 2]) if len(valid_indices) > 0 else 0.0


def evaluate_audio_quality(
    max_freq_hz: float,
    sample_rate: int,
    rms: np.ndarray,
    centroid: np.ndarray,
    flux: np.ndarray,
) -> dict:
    """
    Tumači sirove spektralne i vremenske metrike u strukturiran izveštaj
    o kvalitetu i karakteristikama audio signala.
    """
    nyquist = sample_rate / 2.0
    freq_ratio = max_freq_hz / nyquist if nyquist > 0 else 0.0

    rms_mean = float(np.mean(rms))
    rms_max = float(np.max(rms))
    rms_min = float(np.min(rms))

    cent_mean = float(np.mean(centroid))
    cent_max = float(np.max(centroid))

    flux_mean = float(np.mean(flux))
    flux_max = float(np.max(flux))

    # 1. Procena frekvencijskog opsega / kompresije (cutoff dijagnoza)
    if max_freq_hz <= 0.0 or rms_max < 1e-5:
        bandwidth_grade = "silent_or_empty"
        estimated_source = "Tišina ili neispravan signal"
    elif max_freq_hz >= 19500.0 or freq_ratio >= 0.88:
        bandwidth_grade = "high"
        estimated_source = "Lossless (WAV/FLAC) ili visok bitrejt (320 kbps MP3 / 256+ AAC)"
    elif max_freq_hz >= 17500.0:
        bandwidth_grade = "good"
        estimated_source = "Srednje-visok bitrejt (192–256 kbps MP3/AAC)"
    elif max_freq_hz >= 15500.0:
        bandwidth_grade = "medium"
        estimated_source = "Standardna kompresija (128–160 kbps MP3 — detektovan cutoff oko 16 kHz)"
    else:
        bandwidth_grade = "low"
        estimated_source = f"Nizak bitrejt ili ograničen opseg (cutoff na {max_freq_hz / 1000:.1f} kHz)"

    # 2. Provera dinamičkih anomalija
    warnings_list = []
    if rms_max < 1e-4:
        warnings_list.append("Audio signal je gotovo potpuno tih.")
    if rms_mean > 0 and (rms_max / max(rms_mean, 1e-8)) > 15.0 and flux_max > 50.0:
        warnings_list.append("Detektovani nagli energetski pikovi (tranzijenti ili potencijalni klikovi).")

    return {
        "quality_grade": bandwidth_grade,
        "estimated_source": estimated_source,
        "max_detected_frequency_hz": round(max_freq_hz, 2),
        "max_detected_frequency_khz": round(max_freq_hz / 1000.0, 2),
        "sample_rate_hz": int(sample_rate),
        "nyquist_frequency_hz": round(nyquist, 2),
        "metrics": {
            "rms": {
                "mean": round(rms_mean, 6),
                "max": round(rms_max, 6),
                "min": round(rms_min, 6),
            },
            "spectral_centroid_hz": {
                "mean": round(cent_mean, 2),
                "max": round(cent_max, 2),
            },
            "spectral_flux": {
                "mean": round(flux_mean, 4),
                "max": round(flux_max, 4),
            },
        },
        "warnings": warnings_list,
    }
