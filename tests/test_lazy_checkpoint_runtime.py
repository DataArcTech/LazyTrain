"""Runtime tests for LAZY activation checkpoint placement."""

import os
import sys
import inspect

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infinity.model.cpu_master import CPUMasterModel
from infinity.model.cpu_master import _GPUContext
from infinity.model.cpu_master import _activation_debug_stats
from infinity.nvme_gds import is_gds_python_available


class FakeSchedule:
    def __init__(self, cpu_offload_boundaries=None, nvme_offload_boundaries=None):
        self.cpu_offload_boundaries = set(cpu_offload_boundaries or [])
        self.nvme_offload_boundaries = set(nvme_offload_boundaries or [])

    def is_cpu_offloaded(self, boundary):
        return boundary in self.cpu_offload_boundaries

    def is_nvme_offloaded(self, boundary):
        return boundary in self.nvme_offload_boundaries


class FakeConfig:
    lazy_nvme_offload_dir = "/tmp/lazytrain-nvme-test"
    lazy_nvme_mode = "gds"


def test_lazy_gpu_checkpoint_keeps_detached_reference_without_clone():
    model = object.__new__(CPUMasterModel)
    model.lazy_schedule = FakeSchedule()

    hidden = torch.randn(2, 3, requires_grad=True)
    checkpoints = {}

    model._stash_checkpoint(checkpoints, 1, hidden, ctx=None)

    assert checkpoints[1].data_ptr() == hidden.data_ptr()
    assert checkpoints[1].requires_grad is False


def test_lazy_cpu_offload_requires_runtime_context():
    model = object.__new__(CPUMasterModel)
    model.lazy_schedule = FakeSchedule(cpu_offload_boundaries={1})

    try:
        model._stash_checkpoint({}, 1, torch.randn(2, 3), ctx=None)
    except ValueError as exc:
        assert "activation offload context" in str(exc)
    else:
        raise AssertionError("CPU activation offload must not fall back to a synchronous copy")


def test_lazy_nvme_offload_requires_runtime_context():
    model = object.__new__(CPUMasterModel)
    model.lazy_schedule = FakeSchedule(nvme_offload_boundaries={1})
    model.config = FakeConfig()

    try:
        model._stash_checkpoint({}, 1, torch.randn(2, 3), ctx=None)
    except ValueError as exc:
        assert "NVMe activation offload context" in str(exc)
    else:
        raise AssertionError("NVMe activation offload must not silently stay on GPU")


def test_lazy_nvme_gds_mode_rejects_cpu_tensor_before_staging_fallback():
    model = object.__new__(CPUMasterModel)
    model.lazy_schedule = FakeSchedule(nvme_offload_boundaries={1})
    model.config = FakeConfig()

    class FakeContext:
        gpu_idx = 0

    try:
        model._stash_checkpoint({}, 1, torch.randn(2, 3), ctx=FakeContext())
    except ValueError as exc:
        assert "GDS NVMe activation offload requires a CUDA tensor" in str(exc)
    else:
        raise AssertionError("GDS mode must not fall back to CPU staging implicitly")


def test_activation_debug_stats_reports_nonfinite_values():
    stats = _activation_debug_stats(torch.tensor([1.0, float("inf"), float("nan")]))

    assert stats["finite"] is False
    assert stats["absmax"] == float("inf")
    assert stats["sample_mean_abs"] == float("inf")


def test_lazy_nvme_gds_prefetch_submits_single_read_future():
    class DoneFuture:
        def result(self):
            return "write-complete"

    class RecordingExecutor:
        def __init__(self):
            self.submissions = []

        def submit(self, fn, *args, **kwargs):
            self.submissions.append((fn, args, kwargs))
            return "read-future"

    class FakeContext:
        def __init__(self):
            self.device = torch.device("cuda:0")
            self.activation_nvme_executor = RecordingExecutor()

    model = object.__new__(CPUMasterModel)
    checkpoints = {
        1: {
            "kind": "lazy_nvme_activation",
            "mode": "gds",
            "path": "/tmp/lazytrain-prefetch.gds",
            "shape": (2, 3),
            "dtype": torch.bfloat16,
            "future": DoneFuture(),
        }
    }
    ctx = FakeContext()

    model._prefetch_nvme_checkpoint(checkpoints, 1, ctx)
    model._prefetch_nvme_checkpoint(checkpoints, 1, ctx)

    assert checkpoints[1]["prefetch_future"] == "read-future"
    assert len(ctx.activation_nvme_executor.submissions) == 1
    _, _, kwargs = ctx.activation_nvme_executor.submissions[0]
    assert kwargs == {}


def test_lazy_nvme_gds_materialize_uses_prefetched_tensor(tmp_path):
    expected = torch.ones(2, 3)

    class DoneFuture:
        def result(self):
            return expected

    class FakeContext:
        device = torch.device("cpu")
        activation_nvme_futures = {}

    model = object.__new__(CPUMasterModel)
    checkpoints = {
        1: {
            "kind": "lazy_nvme_activation",
            "mode": "gds",
            "path": str(tmp_path / "already-prefetched.gds"),
            "shape": tuple(expected.shape),
            "dtype": expected.dtype,
            "prefetch_future": DoneFuture(),
        }
    }

    restored = model._materialize_checkpoint(checkpoints, 1, FakeContext())

    assert restored is expected


def test_lazy_nvme_gds_materialize_does_not_global_sync_prefetched_cuda_tensor(monkeypatch, tmp_path):
    calls = []

    class FakeCudaTensor:
        def __init__(self):
            self.device = torch.device("cuda:0")
            self.recorded_stream = None

        def record_stream(self, stream):
            self.recorded_stream = stream

    expected = FakeCudaTensor()

    class DoneFuture:
        def result(self):
            return expected

    class FakeContext:
        def __init__(self):
            self.device = torch.device("cuda:0")
            self.compute_stream = "compute-stream"
            self.activation_nvme_futures = {}
            self.activation_nvme_prefetch_futures = {}

    def fake_synchronize(device=None):
        calls.append(device)

    monkeypatch.setattr("infinity.model.cpu_master.torch.cuda.synchronize", fake_synchronize)

    model = object.__new__(CPUMasterModel)
    ctx = FakeContext()
    checkpoints = {
        1: {
            "kind": "lazy_nvme_activation",
            "mode": "gds",
            "path": str(tmp_path / "prefetched-cuda.gds"),
            "shape": (2, 3),
            "dtype": torch.bfloat16,
            "prefetch_future": DoneFuture(),
        }
    }

    restored = model._materialize_checkpoint(checkpoints, 1, ctx)

    assert restored is expected
    assert calls == []
    assert expected.recorded_stream == ctx.compute_stream


def test_lazy_nvme_gds_materialize_clears_context_prefetch_future(tmp_path):
    expected = torch.ones(2, 3)

    class DoneFuture:
        def result(self):
            return expected

    class FakeContext:
        def __init__(self):
            self.device = torch.device("cpu")
            self.activation_nvme_futures = {}
            self.activation_nvme_prefetch_futures = {1: checkpoints[1]["prefetch_future"]}

    model = object.__new__(CPUMasterModel)
    checkpoints = {
        1: {
            "kind": "lazy_nvme_activation",
            "mode": "gds",
            "path": str(tmp_path / "prefetched-cuda.gds"),
            "shape": tuple(expected.shape),
            "dtype": expected.dtype,
            "prefetch_future": DoneFuture(),
        }
    }
    ctx = FakeContext()

    restored = model._materialize_checkpoint(checkpoints, 1, ctx)

    assert restored is expected
    assert 1 not in ctx.activation_nvme_prefetch_futures


def test_lazy_nvme_gds_materialize_waits_for_compute_stream_before_read(monkeypatch, tmp_path):
    expected = torch.ones(2, 3)

    class FakeFuture:
        def result(self):
            return "write-complete"

    class FakeStream:
        def __init__(self):
            self.synced = False

        def synchronize(self):
            self.synced = True

    class FakeContext:
        def __init__(self):
            self.device = torch.device("cpu")
            self.compute_stream = FakeStream()
            self.activation_nvme_futures = {}

    ctx = FakeContext()

    def fake_read_tensor_gds(*args, **kwargs):
        assert ctx.compute_stream.synced is True
        return expected

    monkeypatch.setattr("infinity.model.cpu_master.read_tensor_gds", fake_read_tensor_gds)

    model = object.__new__(CPUMasterModel)
    checkpoints = {
        1: {
            "kind": "lazy_nvme_activation",
            "mode": "gds",
            "path": str(tmp_path / "activation.gds"),
            "shape": tuple(expected.shape),
            "dtype": expected.dtype,
            "future": FakeFuture(),
        }
    }

    restored = model._materialize_checkpoint(checkpoints, 1, ctx)

    assert restored is expected


def test_lazy_nvme_gds_stashes_immutable_snapshot_when_compute_continues(tmp_path):
    if not torch.cuda.is_available() or not is_gds_python_available():
        return

    class NvmeConfig:
        lazy_nvme_offload_dir = str(tmp_path)
        lazy_nvme_mode = "gds"

    class FakeContext:
        def __init__(self):
            self.device = torch.device("cuda:0")
            self.gpu_idx = 0
            self.compute_stream = torch.cuda.current_stream(device=self.device)

    model = object.__new__(CPUMasterModel)
    model.lazy_schedule = FakeSchedule(nvme_offload_boundaries={1})
    model.config = NvmeConfig()
    ctx = FakeContext()
    hidden = torch.full((64, 1024, 1024), 1.0, dtype=torch.bfloat16, device=ctx.device)
    checkpoints = {}

    model._stash_checkpoint(checkpoints, 1, hidden, ctx=ctx)
    hidden.fill_(7.0)
    restored = model._materialize_checkpoint(checkpoints, 1, ctx)
    torch.cuda.synchronize()

    assert torch.all(restored == 1.0)


def test_lazy_nvme_gds_reuses_released_staging_buffer(monkeypatch, tmp_path):
    if not torch.cuda.is_available():
        return

    class NvmeConfig:
        lazy_nvme_offload_dir = str(tmp_path)
        lazy_nvme_mode = "gds"
        lazy_nvme_gds_staging = True

    class CallbackFuture:
        def __init__(self):
            self.callbacks = []

        def result(self):
            return {"path": "fake"}

        def add_done_callback(self, callback):
            self.callbacks.append(callback)

        def finish(self):
            for callback in self.callbacks:
                callback(self)

    class RecordingExecutor:
        def __init__(self):
            self.submissions = []
            self.futures = []

        def submit(self, fn, *args, **kwargs):
            self.submissions.append((fn, args, kwargs))
            future = CallbackFuture()
            self.futures.append(future)
            return future

    class FakeContext:
        def __init__(self):
            self.device = torch.device("cuda:0")
            self.gpu_idx = 0
            self.compute_stream = torch.cuda.current_stream(device=self.device)
            self.activation_nvme_executor = RecordingExecutor()
            self.activation_nvme_futures = {}
            self.activation_nvme_prefetch_futures = {}

    def fake_read_tensor_gds(path, *, shape, dtype, device):
        return torch.empty(tuple(shape), dtype=dtype, device=device)

    monkeypatch.setattr("infinity.model.cpu_master.read_tensor_gds", fake_read_tensor_gds)

    model = object.__new__(CPUMasterModel)
    model.lazy_schedule = FakeSchedule(nvme_offload_boundaries={1})
    model.config = NvmeConfig()
    ctx = FakeContext()

    checkpoints = {}
    hidden = torch.full((2, 3), 1.0, dtype=torch.bfloat16, device=ctx.device)
    model._stash_checkpoint(checkpoints, 1, hidden, ctx=ctx)
    first_snapshot = ctx.activation_nvme_executor.submissions[-1][1][1]
    torch.cuda.synchronize(ctx.device)

    assert "staging_buffer" not in checkpoints[1]
    assert first_snapshot.data_ptr() != hidden.data_ptr()
    assert torch.all(first_snapshot == 1.0)

    hidden.fill_(7.0)
    torch.cuda.synchronize(ctx.device)
    assert torch.all(first_snapshot == 1.0)

    ctx.activation_nvme_executor.futures[-1].finish()

    checkpoints = {}
    hidden2 = torch.full((2, 3), 2.0, dtype=torch.bfloat16, device=ctx.device)
    model._stash_checkpoint(checkpoints, 1, hidden2, ctx=ctx)
    second_snapshot = ctx.activation_nvme_executor.submissions[-1][1][1]
    torch.cuda.synchronize(ctx.device)

    assert second_snapshot.data_ptr() == first_snapshot.data_ptr()
    assert torch.all(second_snapshot == 2.0)


def test_gpu_context_has_nvme_prefetch_slot():
    assert "activation_nvme_prefetch_futures" in _GPUContext.__slots__


def test_gpu_context_has_nvme_staging_slot():
    assert "activation_nvme_staging_free" in _GPUContext.__slots__


def test_lazy_cpu_offload_records_async_copy_event_when_cuda_available():
    if not torch.cuda.is_available():
        return

    class FakeContext:
        def __init__(self):
            self.device = torch.device("cuda:0")
            self.compute_stream = torch.cuda.current_stream(device=self.device)
            self.activation_offload_stream = torch.cuda.Stream(device=self.device)
            self.activation_offload_events = {}

    model = object.__new__(CPUMasterModel)
    model.lazy_schedule = FakeSchedule(cpu_offload_boundaries={1})
    ctx = FakeContext()
    hidden = torch.randn(2, 3, device=ctx.device)
    checkpoints = {}

    model._stash_checkpoint(checkpoints, 1, hidden, ctx=ctx)

    assert checkpoints[1].device.type == "cpu"
    assert checkpoints[1].is_pinned()
    assert 1 in ctx.activation_offload_events


def test_forward_only_paths_disable_lazy_checkpoint_stashing():
    forward_logits_source = inspect.getsource(CPUMasterModel.forward_logits)
    forward_loss_source = inspect.getsource(CPUMasterModel.forward_loss)

    assert "store_checkpoints=False" in forward_logits_source
    assert "store_checkpoints=False" in forward_loss_source


def test_eval_loss_uses_larger_fallback_chunks_than_training_loss():
    class FakeContext:
        ce_loss = None

    model = object.__new__(CPUMasterModel)

    assert model._eval_loss_chunk_size(FakeContext()) == 64


if __name__ == "__main__":
    test_lazy_gpu_checkpoint_keeps_detached_reference_without_clone()
    test_lazy_cpu_offload_requires_runtime_context()
    test_lazy_nvme_offload_requires_runtime_context()
    test_lazy_nvme_gds_mode_rejects_cpu_tensor_before_staging_fallback()
    test_lazy_cpu_offload_records_async_copy_event_when_cuda_available()
    test_forward_only_paths_disable_lazy_checkpoint_stashing()
    test_eval_loss_uses_larger_fallback_chunks_than_training_loss()
    print("lazy checkpoint runtime tests passed")
