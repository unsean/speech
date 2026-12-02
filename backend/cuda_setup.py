"""Windows CUDA DLL bootstrap for ctranslate2 (faster-whisper).

ctranslate2 needs cuBLAS / cuDNN 9 DLLs. The pip packages
``nvidia-cublas-cu12`` and ``nvidia-cudnn-cu12`` install them under
``site-packages/nvidia/*/bin`` but Windows does not load them automatically,
so we register every such directory before ctranslate2 is first imported.

Import this module BEFORE importing faster_whisper anywhere.
"""

from __future__ import annotations

import os
import sysconfig


def setup_cuda_dlls() -> list[str]:
    """Register NVIDIA pip-package DLL directories. Returns dirs added."""
    added: list[str] = []
    if os.name != "nt":
        return added

    candidates = []
    for key in ("purelib", "platlib"):
        base = sysconfig.get_paths().get(key)
        if base:
            candidates.append(os.path.join(base, "nvidia"))

    for nvidia_dir in candidates:
        if not os.path.isdir(nvidia_dir):
            continue
        for child in os.listdir(nvidia_dir):
            bin_dir = os.path.join(nvidia_dir, child, "bin")
            if os.path.isdir(bin_dir) and bin_dir not in added:
                os.add_dll_directory(bin_dir)
                # Also put on PATH for libraries that use plain LoadLibrary.
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
                added.append(bin_dir)
    return added


setup_cuda_dlls()
