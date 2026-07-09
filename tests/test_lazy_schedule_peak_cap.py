"""Tests for LAZY schedule activation budget calculations."""

from scripts.solve_lazy_train_schedule import compute_activation_budget_bytes


def test_peak_cap_overrides_safety_margin_budget():
    activation_bytes = 4
    baseline_checkpoints = 17

    budget = compute_activation_budget_bytes(
        activation_bytes=activation_bytes,
        baseline_checkpoints=baseline_checkpoints,
        gpu_memory_gb=80.0,
        baseline_peak_gb=60.4,
        safety_margin_gb=4.0,
        peak_cap_gb=70.0,
    )

    expected = baseline_checkpoints * activation_bytes + int((70.0 - 60.4) * 1024**3)
    assert budget == expected


def test_safety_margin_budget_is_used_without_peak_cap():
    activation_bytes = 4
    baseline_checkpoints = 17

    budget = compute_activation_budget_bytes(
        activation_bytes=activation_bytes,
        baseline_checkpoints=baseline_checkpoints,
        gpu_memory_gb=80.0,
        baseline_peak_gb=60.4,
        safety_margin_gb=4.0,
        peak_cap_gb=0.0,
    )

    expected = baseline_checkpoints * activation_bytes + int((80.0 - 60.4 - 4.0) * 1024**3)
    assert budget == expected
