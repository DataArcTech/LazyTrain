"""Runtime tests for LAZY activation checkpoint placement."""

import os
import sys
import inspect

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infinity.model.cpu_master import CPUMasterModel


class FakeSchedule:
    def __init__(self, cpu_offload_boundaries=None):
        self.cpu_offload_boundaries = set(cpu_offload_boundaries or [])

    def is_cpu_offloaded(self, boundary):
        return boundary in self.cpu_offload_boundaries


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
    test_lazy_cpu_offload_records_async_copy_event_when_cuda_available()
    test_forward_only_paths_disable_lazy_checkpoint_stashing()
    test_eval_loss_uses_larger_fallback_chunks_than_training_loss()
    print("lazy checkpoint runtime tests passed")
