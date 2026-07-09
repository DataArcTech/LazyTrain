"""Tests for overlap-aware CPU activation offload scheduling."""

from infinity.scheduler.lazy_train import solve_lazy_activation_schedule


def test_overlap_capacity_allows_cpu_offload_to_reduce_recompute():
    schedule = solve_lazy_activation_schedule(
        num_layers=4,
        activation_bytes=1,
        activation_budget_bytes=2,
        layer_recompute_costs=[10.0, 10.0, 10.0, 10.0],
        max_segment_layers=4,
        cpu_activation_budget_bytes=4,
        cpu_offload_cost=100.0,
        allow_cpu_offload=True,
        skip_block_tail_recompute=True,
        d2h_window_capacity_bytes=[4, 4, 4, 4],
        h2d_window_capacity_bytes=[4, 4, 4, 4],
        d2h_bandwidth_gbps=1.0,
        h2d_bandwidth_gbps=1.0,
    )

    assert schedule.metadata["num_cpu_offload_checkpoints"] > 0
    assert schedule.objective_value < 30.0
    assert schedule.metadata["exposed_activation_comm_ms"] == 0.0


def test_no_overlap_capacity_keeps_expensive_cpu_offload_unused():
    schedule = solve_lazy_activation_schedule(
        num_layers=4,
        activation_bytes=1,
        activation_budget_bytes=2,
        layer_recompute_costs=[10.0, 10.0, 10.0, 10.0],
        max_segment_layers=4,
        cpu_activation_budget_bytes=4,
        cpu_offload_cost=100.0,
        allow_cpu_offload=True,
        skip_block_tail_recompute=True,
        d2h_window_capacity_bytes=[0, 0, 0, 0],
        h2d_window_capacity_bytes=[0, 0, 0, 0],
        d2h_bandwidth_gbps=1e-9,
        h2d_bandwidth_gbps=1e-9,
    )

    assert schedule.metadata["num_cpu_offload_checkpoints"] == 0
    assert schedule.checkpoints == [0, 4]


def test_mandatory_pcie_traffic_consumes_overlap_capacity():
    schedule = solve_lazy_activation_schedule(
        num_layers=4,
        activation_bytes=1,
        activation_budget_bytes=2,
        layer_recompute_costs=[10.0, 10.0, 10.0, 10.0],
        max_segment_layers=4,
        cpu_activation_budget_bytes=4,
        cpu_offload_cost=100.0,
        allow_cpu_offload=True,
        skip_block_tail_recompute=True,
        d2h_window_capacity_bytes=[4, 4, 4, 4],
        h2d_window_capacity_bytes=[4, 4, 4, 4],
        mandatory_d2h_window_bytes=[4, 4, 4, 4],
        mandatory_h2d_window_bytes=[4, 4, 4, 4],
        d2h_bandwidth_gbps=1e-9,
        h2d_bandwidth_gbps=1e-9,
    )

    assert schedule.metadata["num_cpu_offload_checkpoints"] == 0
    assert schedule.metadata["mandatory_d2h_window_bytes"] == [4, 4, 4, 4]
    assert schedule.metadata["mandatory_h2d_window_bytes"] == [4, 4, 4, 4]


if __name__ == "__main__":
    test_overlap_capacity_allows_cpu_offload_to_reduce_recompute()
    test_no_overlap_capacity_keeps_expensive_cpu_offload_unused()
    test_mandatory_pcie_traffic_consumes_overlap_capacity()
    print("overlap offload tests passed")
