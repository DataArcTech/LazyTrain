"""Tests for LAZY-Train NVMe activation offload scheduling."""

import json

from infinity.scheduler.lazy_train import (
    CHECKPOINT_GPU,
    OFFLOAD_CPU,
    OFFLOAD_NVME,
    load_lazy_train_schedule,
    solve_lazy_activation_schedule,
)


def test_schedule_schema_accepts_nvme_activation_policy(tmp_path):
    schedule_path = tmp_path / "lazy_nvme_schedule.json"
    schedule_path.write_text(
        json.dumps(
            {
                "version": 2,
                "num_layers": 4,
                "checkpoints": [0, 2, 4],
                "skip_block_tail_recompute": True,
                "activation_policy": {
                    "0": CHECKPOINT_GPU,
                    "2": OFFLOAD_NVME,
                    "4": CHECKPOINT_GPU,
                },
                "metadata": {},
            }
        )
    )

    schedule = load_lazy_train_schedule(schedule_path)

    assert schedule.nvme_offload_set == {2}
    assert schedule.is_nvme_offloaded(2) is True
    assert schedule.policy_for_boundary(2) == OFFLOAD_NVME


def test_solver_uses_nvme_when_gpu_and_cpu_activation_budgets_are_tight():
    schedule = solve_lazy_activation_schedule(
        num_layers=4,
        activation_bytes=1,
        activation_budget_bytes=2,
        layer_recompute_costs=[10.0, 10.0, 10.0, 10.0],
        max_segment_layers=2,
        cpu_activation_budget_bytes=0,
        nvme_activation_budget_bytes=1,
        cpu_offload_cost=100.0,
        nvme_offload_cost=0.1,
        nvme_transfer_mode="gds",
        allow_cpu_offload=False,
        allow_nvme_offload=True,
        skip_block_tail_recompute=True,
    )

    assert schedule.version == 2
    assert schedule.checkpoints == [0, 2, 4]
    assert schedule.metadata["num_gpu_checkpoints"] == 2
    assert schedule.metadata["num_cpu_offload_checkpoints"] == 0
    assert schedule.metadata["num_nvme_offload_checkpoints"] == 1
    assert schedule.metadata["nvme_transfer_mode"] == "gds"
    assert schedule.nvme_offload_set == {2}


def test_nvme_activation_offload_consumes_pcie_and_nvme_overlap_windows():
    schedule = solve_lazy_activation_schedule(
        num_layers=4,
        activation_bytes=4,
        activation_budget_bytes=8,
        layer_recompute_costs=[10.0, 10.0, 10.0, 10.0],
        max_segment_layers=2,
        cpu_activation_budget_bytes=0,
        nvme_activation_budget_bytes=4,
        allow_cpu_offload=False,
        allow_nvme_offload=True,
        skip_block_tail_recompute=True,
        d2h_window_capacity_bytes=[0, 0, 0, 0],
        h2d_window_capacity_bytes=[0, 0, 0, 0],
        nvme_write_window_capacity_bytes=[0, 0, 0, 0],
        nvme_read_window_capacity_bytes=[0, 0, 0, 0],
        d2h_bandwidth_gbps=1.0,
        h2d_bandwidth_gbps=1.0,
        nvme_write_bandwidth_gbps=1.0,
        nvme_read_bandwidth_gbps=1.0,
    )

    assert schedule.metadata["num_nvme_offload_checkpoints"] == 1
    assert sum(schedule.metadata["incremental_d2h_exposed_bytes"]) == 4.0
    assert sum(schedule.metadata["incremental_h2d_exposed_bytes"]) == 4.0
    assert sum(schedule.metadata["incremental_nvme_write_exposed_bytes"]) == 4.0
    assert sum(schedule.metadata["incremental_nvme_read_exposed_bytes"]) == 4.0


def test_overlap_schedule_tiebreaks_hidden_transfers_toward_cpu_before_nvme():
    schedule = solve_lazy_activation_schedule(
        num_layers=4,
        activation_bytes=1,
        activation_budget_bytes=2,
        layer_recompute_costs=[0.0, 0.0, 0.0, 0.0],
        max_segment_layers=2,
        cpu_activation_budget_bytes=1,
        nvme_activation_budget_bytes=1,
        allow_cpu_offload=True,
        allow_nvme_offload=True,
        skip_block_tail_recompute=True,
        d2h_window_capacity_bytes=[10, 10, 10, 10],
        h2d_window_capacity_bytes=[10, 10, 10, 10],
        nvme_write_window_capacity_bytes=[10, 10, 10, 10],
        nvme_read_window_capacity_bytes=[10, 10, 10, 10],
        d2h_bandwidth_gbps=1.0,
        h2d_bandwidth_gbps=1.0,
        nvme_write_bandwidth_gbps=1.0,
        nvme_read_bandwidth_gbps=1.0,
        checkpoint_penalty=0.01,
        hidden_cpu_offload_tiebreak_ms=0.0,
        hidden_nvme_offload_tiebreak_ms=0.001,
    )

    assert schedule.metadata["exposed_activation_comm_ms"] == 0.0
    assert schedule.metadata["exposed_nvme_comm_ms"] == 0.0
    assert schedule.metadata["num_cpu_offload_checkpoints"] == 1
    assert schedule.metadata["num_nvme_offload_checkpoints"] == 0
    assert schedule.activation_policy["2"] == OFFLOAD_CPU


def test_solver_reference_edge_tiebreak_preserves_known_fast_block_path():
    reference_edges = [(0, 1), (1, 3), (3, 4)]

    schedule = solve_lazy_activation_schedule(
        num_layers=4,
        activation_bytes=1,
        activation_budget_bytes=4,
        layer_recompute_costs=[0.0, 0.0, 0.0, 0.0],
        max_segment_layers=2,
        allow_cpu_offload=False,
        allow_nvme_offload=False,
        skip_block_tail_recompute=True,
        checkpoint_penalty=0.0,
        reference_edges=reference_edges,
        reference_edge_tiebreak_ms=0.001,
    )

    assert [tuple(edge) for edge in schedule.metadata["selected_edges"]] == reference_edges
    assert schedule.metadata["reference_edges"] == [[0, 1], [1, 3], [3, 4]]
    assert schedule.metadata["reference_edge_tiebreak_ms"] == 0.001


def test_solver_locked_edges_force_reference_block_path():
    locked_edges = [(0, 1), (1, 3), (3, 4)]

    schedule = solve_lazy_activation_schedule(
        num_layers=4,
        activation_bytes=1,
        activation_budget_bytes=4,
        layer_recompute_costs=[10.0, 10.0, 10.0, 10.0],
        max_segment_layers=2,
        allow_cpu_offload=False,
        allow_nvme_offload=False,
        skip_block_tail_recompute=True,
        checkpoint_penalty=1.0,
        locked_edges=locked_edges,
    )

    assert [tuple(edge) for edge in schedule.metadata["selected_edges"]] == locked_edges
    assert schedule.metadata["locked_edges"] == [[0, 1], [1, 3], [3, 4]]


def test_solver_locked_gpu_checkpoints_preserve_reference_gpu_tier():
    locked_edges = [(0, 1), (1, 2), (2, 4)]

    schedule = solve_lazy_activation_schedule(
        num_layers=4,
        activation_bytes=1,
        activation_budget_bytes=2,
        layer_recompute_costs=[10.0, 10.0, 10.0, 10.0],
        max_segment_layers=2,
        cpu_activation_budget_bytes=1,
        nvme_activation_budget_bytes=1,
        allow_cpu_offload=True,
        allow_nvme_offload=True,
        skip_block_tail_recompute=True,
        locked_edges=locked_edges,
        locked_gpu_checkpoints=[0, 4],
    )

    assert schedule.gpu_checkpoint_set == {0, 4}
    assert schedule.metadata["locked_gpu_checkpoints"] == [0, 4]
    assert schedule.metadata["num_cpu_offload_checkpoints"] == 1
    assert schedule.metadata["num_nvme_offload_checkpoints"] == 1
