import ctypes
import torch
import numpy as np
import matplotlib.pyplot as plt
import librosa
from pathlib import Path
from src.cuda_loader import load_cuda_kernels

THRESHOLD_DB = -85

def get_max_frequency(spec_db, freqs):
    above = spec_db > THRESHOLD_DB
    consecutive_3 = above[:-2] & above[1:-1] & above[2:]
    valid_indices = np.where(consecutive_3)[0]
    return freqs[valid_indices[-1] + 2] if len(valid_indices) > 0 else 0.0

def benchmark_gpu(fn, warmup=20, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(iters):
        fn()
    end_event.record()

    torch.cuda.synchronize()
    return start_event.elapsed_time(end_event) / iters

def analyze_audio_file(file_path: str, run_benchmark: bool = True, show_plot: bool = True):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU nije dostupan na ovoj mašini. Pokreni preko Google Colaba ili na PC-ju sa NVIDIA karticom.")

    lib = load_cuda_kernels()
    fname = Path(file_path).name

    y, sr = librosa.load(file_path, sr=None, mono=True)
    print(f"[{fname}] Sample rate: {sr} Hz")

    y_gpu = torch.from_numpy(y).to(device="cuda", dtype=torch.float32)
    hann = torch.hann_window(2048, periodic=True, device="cuda")
    mag_spec = torch.abs(torch.stft(y_gpu, n_fft=2048, hop_length=512, window=hann, return_complex=True)).contiguous()

    F, T = mag_spec.shape
    mean_spec = torch.zeros(F, device="cuda", dtype=torch.float32)
    rms_spec = torch.zeros(T, device="cuda", dtype=torch.float32)
    cent_spec = torch.zeros(T, device="cuda", dtype=torch.float32)
    flux_spec = torch.zeros(T, device="cuda", dtype=torch.float32)

    df = float(sr / 2048.0)

    call_mean = lambda: lib.run_mean_spec(
        ctypes.c_void_p(mag_spec.data_ptr()),
        ctypes.c_void_p(mean_spec.data_ptr()),
        F,
        T
    )

    call_temporal = lambda: lib.run_temporal_metrics(
        ctypes.c_void_p(mag_spec.data_ptr()),
        ctypes.c_void_p(rms_spec.data_ptr()),
        ctypes.c_void_p(cent_spec.data_ptr()),
        ctypes.c_void_p(flux_spec.data_ptr()),
        F,
        T,
        ctypes.c_float(df)
    )

    if run_benchmark:
        mean_time_ms = benchmark_gpu(call_mean, warmup=20, iters=100)
        temporal_time_ms = benchmark_gpu(call_temporal, warmup=20, iters=100)
        total_cuda_ms = mean_time_ms + temporal_time_ms

        print(f"\n--- CUDA BENCHMARK ({F}x{T} matrix, average on 100) ---")
        print(f"  mean_spec_kernel (float4 + Warp Shuffle): {mean_time_ms:.4f} ms ({mean_time_ms * 1000:.1f} µs)")
        print(f"  temporal_metrics_kernel (Fused):          {temporal_time_ms:.4f} ms ({temporal_time_ms * 1000:.1f} µs)")
        print(f"  TOTAL (both kernels):                     {total_cuda_ms:.4f} ms ({total_cuda_ms * 1000:.1f} µs)\n")
    else:
        call_mean()
        call_temporal()
        torch.cuda.synchronize()

    freqs = np.linspace(0, sr / 2, F)
    spec_db = mean_spec.cpu().numpy()
    spec_db = spec_db - np.max(spec_db)

    max_freq = get_max_frequency(spec_db, freqs)
    rms_cpu = rms_spec.cpu().numpy()
    cent_cpu = cent_spec.cpu().numpy()
    flux_cpu = flux_spec.cpu().numpy()

    print(f"[{fname}] Max detected frequency (above {THRESHOLD_DB} dB): {max_freq:.1f} Hz ({max_freq / 1000:.2f} kHz)")
    print(f"[{fname}] RMS energy -> Average: {np.mean(rms_cpu):.4f} | Max: {np.max(rms_cpu):.4f} | Min: {np.min(rms_cpu):.4f}")
    print(f"[{fname}] Spectral Centroid -> Average: {np.mean(cent_cpu):.1f} Hz | Max: {np.max(cent_cpu):.1f} Hz")
    print(f"[{fname}] Flux -> Average: {np.mean(flux_cpu):.1f} | Max: {np.max(flux_cpu):.1f}")

    if show_plot:
        plt.figure(figsize=(10, 4))
        plt.plot(freqs, spec_db, label=fname)
        plt.title("Average frequency spectrum (Detection MP3 cut)")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Energy (dB)")
        plt.grid(True)
        plt.legend()
        plt.show()

    return {
        "max_freq_hz": float(max_freq),
        "rms": rms_cpu,
        "centroid": cent_cpu,
        "flux": flux_cpu,
    }
