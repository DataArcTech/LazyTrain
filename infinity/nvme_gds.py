"""Minimal cuFile-backed NVMe activation IO helpers.

This module intentionally keeps the interface small: write a contiguous CUDA
tensor to a raw file, then read it back into a CUDA tensor with the same shape
and dtype. Metadata lives in the caller's checkpoint handle.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Sequence

import torch


VALID_NVME_MODES = {"gds", "cpu_staging"}

_DRIVER_LOCK = threading.Lock()
_DRIVER_OPENED = False
_GDS_IO_LOCK = threading.Lock()


def validate_nvme_mode(mode: str) -> str:
    normalized = str(mode or "gds").strip().lower()
    if normalized not in VALID_NVME_MODES:
        raise ValueError(
            f"lazy_nvme_mode must be one of {sorted(VALID_NVME_MODES)}, got {mode!r}"
        )
    return normalized


def is_gds_python_available() -> bool:
    try:
        import numpy  # noqa: F401
        from cuda.bindings import cufile  # noqa: F401
    except Exception:
        return False
    return True


def _require_gds_modules():
    try:
        import numpy as np
        from cuda.bindings import cufile
    except Exception as exc:
        raise RuntimeError(
            "lazy_nvme_mode=gds requires cuda.bindings.cufile and numpy"
        ) from exc
    return np, cufile


def _ensure_driver_open(cufile) -> None:
    global _DRIVER_OPENED
    if _DRIVER_OPENED:
        return
    with _DRIVER_LOCK:
        if not _DRIVER_OPENED:
            cufile.driver_open()
            _DRIVER_OPENED = True


def _open_cufile_handle(path: str, flags: int, nbytes: int | None = None):
    np, cufile = _require_gds_modules()
    _ensure_driver_open(cufile)

    direct_flag = getattr(os, "O_DIRECT", 0)
    fd = os.open(path, flags | direct_flag, 0o600)
    if nbytes is not None and nbytes > 0:
        try:
            os.posix_fallocate(fd, 0, nbytes)
        except OSError:
            os.ftruncate(fd, nbytes)

    desc = np.zeros(1, dtype=cufile.descr_dtype)
    desc["type"][0] = int(cufile.FileHandleType.OPAQUE_FD)
    desc["handle"]["fd"][0] = fd
    desc["fs_ops"][0] = 0
    fh = cufile.handle_register(desc.ctypes.data)
    return cufile, fd, fh


def _close_cufile_handle(cufile, fd: int, fh: int) -> None:
    try:
        cufile.handle_deregister(fh)
    finally:
        os.close(fd)


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _set_cuda_device(device: torch.device | str | int) -> torch.device:
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"GDS NVMe activation IO requires a CUDA device, got {device}")
    torch.cuda.set_device(torch.cuda.current_device() if device.index is None else device)
    return device


def write_tensor_gds(path: str, tensor: torch.Tensor) -> dict[str, object]:
    if tensor.device.type != "cuda":
        raise ValueError("GDS NVMe activation offload requires a CUDA tensor")
    _set_cuda_device(tensor.device)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()

    nbytes = _tensor_nbytes(tensor)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with _GDS_IO_LOCK:
        cufile, fd, fh = _open_cufile_handle(
            path,
            os.O_CREAT | os.O_RDWR,
            nbytes=nbytes,
        )
        try:
            cufile.buf_register(tensor.data_ptr(), nbytes, 0)
            try:
                cufile.write(fh, tensor.data_ptr(), nbytes, 0, 0)
            finally:
                cufile.buf_deregister(tensor.data_ptr())
        finally:
            _close_cufile_handle(cufile, fd, fh)

    return {
        "path": path,
        "shape": tuple(tensor.shape),
        "dtype": str(tensor.dtype),
        "nbytes": nbytes,
    }


def read_tensor_gds(
    path: str,
    *,
    shape: Sequence[int],
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    device = _set_cuda_device(device)
    tensor = torch.empty(tuple(int(x) for x in shape), dtype=dtype, device=device)
    nbytes = _tensor_nbytes(tensor)
    with _GDS_IO_LOCK:
        cufile, fd, fh = _open_cufile_handle(path, os.O_RDONLY)
        try:
            cufile.buf_register(tensor.data_ptr(), nbytes, 0)
            try:
                cufile.read(fh, tensor.data_ptr(), nbytes, 0, 0)
            finally:
                cufile.buf_deregister(tensor.data_ptr())
        finally:
            _close_cufile_handle(cufile, fd, fh)
    torch.cuda.synchronize(device)
    return tensor
