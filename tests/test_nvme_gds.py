"""Smoke tests for cuFile-backed NVMe activation IO."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch

import infinity.nvme_gds as nvme_gds
from infinity.nvme_gds import is_gds_python_available, read_tensor_gds, write_tensor_gds


def test_gds_roundtrip_cuda_tensor_when_available(tmp_path):
    if not torch.cuda.is_available() or not is_gds_python_available():
        return

    path = tmp_path / "activation.gds"
    src = torch.arange(1024 * 1024, dtype=torch.uint8, device="cuda")

    meta = write_tensor_gds(str(path), src)
    dst = read_tensor_gds(
        str(path),
        shape=meta["shape"],
        dtype=src.dtype,
        device=src.device,
    )
    torch.cuda.synchronize()

    assert torch.equal(src, dst)


def test_gds_read_synchronizes_before_return(monkeypatch):
    if not torch.cuda.is_available():
        return

    class FakeCufile:
        def buf_register(self, *args):
            return None

        def read(self, *args):
            return 0

        def buf_deregister(self, *args):
            return None

    calls = []
    monkeypatch.setattr(
        nvme_gds,
        "_open_cufile_handle",
        lambda path, flags: (FakeCufile(), 1, 2),
    )
    monkeypatch.setattr(nvme_gds, "_close_cufile_handle", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: calls.append(device))

    read_tensor_gds(
        "/tmp/fake.gds",
        shape=(2, 3),
        dtype=torch.bfloat16,
        device=torch.device("cuda:0"),
    )

    assert calls == [torch.device("cuda:0")]


def test_gds_helpers_set_cuda_device_before_cufile_calls(monkeypatch, tmp_path):
    if not torch.cuda.is_available():
        return

    class FakeCufile:
        def buf_register(self, *args):
            return None

        def write(self, *args):
            return 0

        def read(self, *args):
            return 0

        def buf_deregister(self, *args):
            return None

    monkeypatch.setattr(
        nvme_gds,
        "_open_cufile_handle",
        lambda path, flags, nbytes=None: (FakeCufile(), 1, 2),
    )
    monkeypatch.setattr(nvme_gds, "_close_cufile_handle", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    calls = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: calls.append(torch.device(device)))

    src = torch.empty(8, dtype=torch.uint8, device="cuda")
    path = tmp_path / "activation.gds"

    write_tensor_gds(str(path), src)
    read_tensor_gds(str(path), shape=src.shape, dtype=src.dtype, device=src.device)

    assert calls == [src.device, src.device]


def test_gds_read_accepts_cuda_device_without_explicit_index(monkeypatch):
    if not torch.cuda.is_available():
        return

    class FakeCufile:
        def buf_register(self, *args):
            return None

        def read(self, *args):
            return 0

        def buf_deregister(self, *args):
            return None

    monkeypatch.setattr(
        nvme_gds,
        "_open_cufile_handle",
        lambda path, flags: (FakeCufile(), 1, 2),
    )
    monkeypatch.setattr(nvme_gds, "_close_cufile_handle", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    calls = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: calls.append(device))

    tensor = read_tensor_gds(
        "/tmp/fake.gds",
        shape=(2, 3),
        dtype=torch.uint8,
        device="cuda",
    )

    assert tensor.device.type == "cuda"
    assert calls == [0]


def test_gds_cufile_buffer_ops_are_serialized(monkeypatch, tmp_path):
    if not torch.cuda.is_available():
        return

    class FakeCufile:
        def __init__(self):
            self.lock = threading.Lock()
            self.active = 0
            self.max_active = 0

        def buf_register(self, *args):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.02)

        def write(self, *args):
            time.sleep(0.02)
            return 0

        def buf_deregister(self, *args):
            with self.lock:
                self.active -= 1

    fake = FakeCufile()
    monkeypatch.setattr(
        nvme_gds,
        "_open_cufile_handle",
        lambda path, flags, nbytes=None: (fake, 1, 2),
    )
    monkeypatch.setattr(nvme_gds, "_close_cufile_handle", lambda *args: None)

    tensors = [torch.empty(1024, dtype=torch.uint8, device="cuda") for _ in range(2)]

    def write_one(index):
        write_tensor_gds(str(tmp_path / f"activation_{index}.gds"), tensors[index])

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(write_one, range(2)))

    assert fake.max_active == 1
