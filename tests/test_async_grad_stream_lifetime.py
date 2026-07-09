"""Regression tests for async GPU-to-CPU gradient copies."""

from pathlib import Path


def test_gpu_grad_storage_is_recorded_before_async_release():
    """Every async grad D2H path must keep source storage alive on grad_stream."""
    source_path = Path(__file__).resolve().parents[1] / "infinity" / "model" / "cpu_master.py"
    lines = source_path.read_text().splitlines()

    missing = []
    for idx, line in enumerate(lines):
        if "p_gpu.grad = None" not in line:
            continue
        window = "\n".join(lines[max(0, idx - 5): idx + 1])
        if "p_gpu.grad.record_stream(ctx.grad_stream)" not in window:
            missing.append(idx + 1)

    assert not missing, (
        "GPU grad storage is cleared without record_stream before async D2H copy "
        f"at cpu_master.py lines {missing}"
    )
