import ctypes
import subprocess
import platform
from pathlib import Path

def load_cuda_kernels():
    root_dir = Path(__file__).resolve().parent.parent
    cuda_dir = root_dir / "cuda"
    build_dir = root_dir / "build"
    build_dir.mkdir(exist_ok=True)

    is_windows = platform.system() == "Windows"
    ext = ".dll" if is_windows else ".so"
    lib_path = build_dir / f"dsp_kernels{ext}"

    cu_files = [
        cuda_dir / "mean_spec_kernel.cu",
        cuda_dir / "temporal_metrics_kernel.cu",
    ]

    needs_compile = not lib_path.exists() or any(
        cu.stat().st_mtime > lib_path.stat().st_mtime for cu in cu_files
    )

    if needs_compile:
        cmd = [
            "nvcc", "-O3", "-arch=native",
            *([] if is_windows else ["--compiler-options", "-fPIC"]),
            "-shared",
            *[str(f) for f in cu_files],
            "-o", str(lib_path),
        ]
        print(f"[CUDA Build] Kompajliranje kernela: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(lib_path))

    lib.run_mean_spec.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.run_temporal_metrics.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_float
    ]
    return lib
