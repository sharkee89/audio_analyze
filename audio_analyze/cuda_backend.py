import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import warnings
from pathlib import Path
from typing import Optional
import torch

_CACHED_LIB: Optional[ctypes.CDLL] = None
_CUDA_INIT_FAILED: bool = False


def _get_cache_dir() -> Path:
    if platform.system() == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    cache_dir = base / "audio_analyze"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _find_vcvars64() -> Optional[Path]:
    program_files = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = Path(program_files) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.exists():
        return None
    try:
        result = subprocess.run(
            [
                str(vswhere), "-latest", "-products", "*",
                "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property", "installationPath",
            ],
            check=True, capture_output=True, text=True,
        )
    except Exception:
        return None
    install_path = result.stdout.strip()
    if not install_path:
        return None
    vcvars = Path(install_path) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    return vcvars if vcvars.exists() else None


def _run_nvcc(cmd: list[str], is_windows: bool) -> None:
    if is_windows and shutil.which("cl") is None:
        vcvars = _find_vcvars64()
        if vcvars is None:
            raise RuntimeError("cl.exe not found in PATH and no Visual Studio C++ tools detected")
        cmd_line = f'call "{vcvars}" >nul && {subprocess.list2cmdline(cmd)}'
        subprocess.run(cmd_line, check=True, capture_output=True, text=True, shell=True)
        return
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def get_cuda_lib() -> Optional[ctypes.CDLL]:
    global _CACHED_LIB, _CUDA_INIT_FAILED

    if _CACHED_LIB is not None:
        return _CACHED_LIB
    if _CUDA_INIT_FAILED or not torch.cuda.is_available():
        return None

    pkg_dir = Path(__file__).resolve().parent
    cuda_dir = pkg_dir / "cuda"
    cu_files = [
        cuda_dir / "mean_spec_kernel.cu",
        cuda_dir / "temporal_metrics_kernel.cu",
    ]

    if not all(f.exists() for f in cu_files):
        _CUDA_INIT_FAILED = True
        return None

    major, minor = torch.cuda.get_device_capability(0)
    hasher = hashlib.sha256(f"sm_{major}{minor}".encode())
    for cu in cu_files:
        hasher.update(cu.read_bytes())
    build_hash = hasher.hexdigest()[:12]

    is_windows = platform.system() == "Windows"
    ext = ".dll" if is_windows else ".so"
    lib_path = _get_cache_dir() / f"dsp_kernels_{build_hash}{ext}"

    if not lib_path.exists():
        cmd = [
            "nvcc", "-O3", "-arch=native",
            *([] if is_windows else ["--compiler-options", "-fPIC"]),
            "-shared",
            *[str(f) for f in cu_files],
            "-o", str(lib_path),
        ]
        try:
            _run_nvcc(cmd, is_windows)
        except Exception as exc:
            warnings.warn(
                f"[audio_analyze] nvcc compilation failed ({exc}). "
                "Falling back to PyTorch.",
                RuntimeWarning,
            )
            _CUDA_INIT_FAILED = True
            return None

    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.run_mean_spec.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.run_temporal_metrics.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        _CACHED_LIB = lib
        return _CACHED_LIB
    except Exception as exc:
        warnings.warn(
            f"[audio_analyze] Failed to load CUDA library ({exc}). "
            "Falling back to PyTorch.",
            RuntimeWarning,
        )
        _CUDA_INIT_FAILED = True
        return None


def compute_mean_spec_cuda(lib: ctypes.CDLL, mag_spec: torch.Tensor) -> torch.Tensor:
    F, T = mag_spec.shape
    mean_spec = torch.zeros(F, device="cuda", dtype=torch.float32)
    lib.run_mean_spec(
        ctypes.c_void_p(mag_spec.data_ptr()),
        ctypes.c_void_p(mean_spec.data_ptr()),
        F,
        T,
    )
    return mean_spec


def compute_temporal_metrics_cuda(
    lib: ctypes.CDLL, mag_spec: torch.Tensor, df: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    F, T = mag_spec.shape
    rms_spec = torch.zeros(T, device="cuda", dtype=torch.float32)
    cent_spec = torch.zeros(T, device="cuda", dtype=torch.float32)
    flux_spec = torch.zeros(T, device="cuda", dtype=torch.float32)

    lib.run_temporal_metrics(
        ctypes.c_void_p(mag_spec.data_ptr()),
        ctypes.c_void_p(rms_spec.data_ptr()),
        ctypes.c_void_p(cent_spec.data_ptr()),
        ctypes.c_void_p(flux_spec.data_ptr()),
        F,
        T,
        ctypes.c_float(df),
    )
    return rms_spec, cent_spec, flux_spec
