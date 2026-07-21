"""PySCIPOpt-backed LAZY-Train activation schedule.

The schedule chooses explicit activation materialization boundaries for the
CPU-master training path. A boundary can be kept as a GPU checkpoint, offloaded
to CPU and reloaded for backward, or omitted and supplied by recompute.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


CHECKPOINT_GPU = "checkpoint_gpu"
OFFLOAD_CPU = "offload_cpu"
OFFLOAD_NVME = "offload_nvme"
RECOMPUTE = "recompute"
CHECKPOINT_POLICIES = {CHECKPOINT_GPU, OFFLOAD_CPU, OFFLOAD_NVME}
VALID_ACTIVATION_POLICIES = CHECKPOINT_POLICIES | {RECOMPUTE}


@dataclass(frozen=True)
class LazyTrainSchedule:
    version: int
    num_layers: int
    checkpoints: List[int]
    skip_block_tail_recompute: bool
    activation_policy: Dict[str, str]
    objective_value: Optional[float]
    metadata: Dict[str, object]

    @property
    def checkpoint_set(self) -> set[int]:
        return set(self.checkpoints)

    @property
    def gpu_checkpoint_set(self) -> set[int]:
        return {
            int(i)
            for i, policy in self.activation_policy.items()
            if policy == CHECKPOINT_GPU
        }

    @property
    def cpu_offload_set(self) -> set[int]:
        return {
            int(i)
            for i, policy in self.activation_policy.items()
            if policy == OFFLOAD_CPU
        }

    @property
    def nvme_offload_set(self) -> set[int]:
        return {
            int(i)
            for i, policy in self.activation_policy.items()
            if policy == OFFLOAD_NVME
        }

    def policy_for_boundary(self, boundary: int) -> str:
        return self.activation_policy.get(str(boundary), RECOMPUTE)

    def is_cpu_offloaded(self, boundary: int) -> bool:
        return self.policy_for_boundary(boundary) == OFFLOAD_CPU

    def is_nvme_offloaded(self, boundary: int) -> bool:
        return self.policy_for_boundary(boundary) == OFFLOAD_NVME

    def blocks(self) -> List[Tuple[int, int]]:
        return list(zip(self.checkpoints[:-1], self.checkpoints[1:]))


def _validate_checkpoints(num_layers: int, checkpoints: Sequence[int]) -> List[int]:
    checkpoints = sorted(set(int(x) for x in checkpoints))
    if not checkpoints:
        raise ValueError("LAZY schedule checkpoints must not be empty")
    if checkpoints[0] != 0:
        raise ValueError("LAZY schedule must checkpoint layer boundary 0")
    if checkpoints[-1] != num_layers:
        raise ValueError(f"LAZY schedule must checkpoint final boundary {num_layers}")
    for prev, cur in zip(checkpoints[:-1], checkpoints[1:]):
        if cur <= prev:
            raise ValueError("LAZY schedule checkpoints must be strictly increasing")
    if any(x < 0 or x > num_layers for x in checkpoints):
        raise ValueError("LAZY schedule checkpoint out of layer range")
    return checkpoints


def _validate_activation_policy(
    num_layers: int,
    checkpoints: Sequence[int],
    activation_policy: Dict[str, str],
) -> Dict[str, str]:
    checkpoint_set = set(checkpoints)
    normalized = {}
    for i in range(num_layers + 1):
        default = CHECKPOINT_GPU if i in checkpoint_set else RECOMPUTE
        policy = activation_policy.get(str(i), activation_policy.get(i, default))
        if policy not in VALID_ACTIVATION_POLICIES:
            raise ValueError(
                f"invalid LAZY activation policy for boundary {i}: {policy}"
            )
        normalized[str(i)] = policy

    for i in range(num_layers + 1):
        policy = normalized[str(i)]
        if i in checkpoint_set and policy not in CHECKPOINT_POLICIES:
            raise ValueError(
                f"LAZY schedule checkpoint boundary {i} has non-checkpoint policy {policy}"
            )
        if i not in checkpoint_set and policy in CHECKPOINT_POLICIES:
            raise ValueError(
                f"LAZY activation policy marks boundary {i} as {policy}, "
                "but it is missing from checkpoints"
            )

    # Boundary 0 is the embedding output and boundary N is consumed immediately
    # by the norm/loss path. Keep both resident on GPU for the first executor.
    if normalized["0"] != CHECKPOINT_GPU:
        raise ValueError("LAZY schedule boundary 0 must be checkpoint_gpu")
    if normalized[str(num_layers)] != CHECKPOINT_GPU:
        raise ValueError(f"LAZY schedule boundary {num_layers} must be checkpoint_gpu")

    return normalized


def load_lazy_train_schedule(path: str | Path) -> LazyTrainSchedule:
    path = Path(path)
    with path.open("r") as f:
        payload = json.load(f)

    version = int(payload.get("version", 1))
    num_layers = int(payload["num_layers"])
    checkpoints = _validate_checkpoints(num_layers, payload["checkpoints"])
    activation_policy = _validate_activation_policy(
        num_layers,
        checkpoints,
        payload.get("activation_policy", {}),
    )

    return LazyTrainSchedule(
        version=version,
        num_layers=num_layers,
        checkpoints=checkpoints,
        skip_block_tail_recompute=bool(payload.get("skip_block_tail_recompute", True)),
        activation_policy=dict(activation_policy),
        objective_value=payload.get("objective_value"),
        metadata=dict(payload.get("metadata", {})),
    )


def solve_lazy_activation_schedule(
    *,
    num_layers: int,
    activation_bytes: int,
    activation_budget_bytes: int,
    layer_recompute_costs: Sequence[float],
    max_segment_layers: int,
    cpu_activation_budget_bytes: Optional[int] = None,
    nvme_activation_budget_bytes: Optional[int] = None,
    cpu_offload_cost: float = 1e9,
    nvme_offload_cost: float = 1e9,
    hidden_cpu_offload_tiebreak_ms: float = 0.0,
    hidden_nvme_offload_tiebreak_ms: float = 0.0,
    d2h_window_capacity_bytes: Optional[Sequence[int]] = None,
    h2d_window_capacity_bytes: Optional[Sequence[int]] = None,
    nvme_write_window_capacity_bytes: Optional[Sequence[int]] = None,
    nvme_read_window_capacity_bytes: Optional[Sequence[int]] = None,
    mandatory_d2h_window_bytes: Optional[Sequence[int]] = None,
    mandatory_h2d_window_bytes: Optional[Sequence[int]] = None,
    d2h_bandwidth_gbps: float = 0.0,
    h2d_bandwidth_gbps: float = 0.0,
    nvme_write_bandwidth_gbps: float = 0.0,
    nvme_read_bandwidth_gbps: float = 0.0,
    nvme_transfer_mode: str = "gds",
    allow_cpu_offload: bool = True,
    allow_nvme_offload: bool = False,
    skip_block_tail_recompute: bool = True,
    checkpoint_penalty: float = 0.0,
    reference_edges: Optional[Sequence[Tuple[int, int]]] = None,
    reference_edge_tiebreak_ms: float = 0.0,
    locked_edges: Optional[Sequence[Tuple[int, int]]] = None,
    locked_gpu_checkpoints: Optional[Sequence[int]] = None,
    time_limit_sec: float = 30.0,
    mip_gap: float = 0.0,
) -> LazyTrainSchedule:
    """Solve explicit checkpoint placement with PySCIPOpt.

    The model is a shortest-path MILP over layer boundaries. An interval
    `(s, e)` means boundary `s` and `e` are materialized boundaries and layers
    `[s, e)` are one backward recompute block. Each materialized boundary is
    assigned to GPU checkpoint memory, CPU activation offload, or NVMe activation
    offload. Boundaries not selected by the path are supplied by recompute. With
    zero-waste recompute, the final output of each block is not recomputed
    because it is not consumed by the backward pass.
    """
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    if len(layer_recompute_costs) != num_layers:
        raise ValueError("layer_recompute_costs length must equal num_layers")
    if max_segment_layers <= 0:
        raise ValueError("max_segment_layers must be positive")
    reference_edge_tiebreak_ms = max(0.0, float(reference_edge_tiebreak_ms))

    def normalize_edges(raw_edges: Optional[Sequence[Tuple[int, int]]], label: str) -> set[Tuple[int, int]]:
        normalized: set[Tuple[int, int]] = set()
        if not raw_edges:
            return normalized
        for raw_s, raw_e in raw_edges:
            edge_key = (int(raw_s), int(raw_e))
            if edge_key[0] < 0 or edge_key[1] > num_layers or edge_key[0] >= edge_key[1]:
                raise ValueError(f"invalid {label} edge {edge_key}")
            if edge_key[1] - edge_key[0] > max_segment_layers:
                raise ValueError(f"{label} edge {edge_key} exceeds max_segment_layers")
            normalized.add(edge_key)
        return normalized

    locked_edge_set = normalize_edges(locked_edges, "locked")
    reference_edge_set: set[Tuple[int, int]] = set()
    reference_edge_set = normalize_edges(reference_edges, "reference")
    locked_gpu_checkpoint_set: set[int] = set()
    if locked_gpu_checkpoints:
        locked_gpu_checkpoint_set = {int(item) for item in locked_gpu_checkpoints}
        invalid_boundaries = [
            item for item in locked_gpu_checkpoint_set if item < 0 or item > num_layers
        ]
        if invalid_boundaries:
            raise ValueError(f"invalid locked GPU checkpoint boundaries {invalid_boundaries}")
    nvme_transfer_mode = str(nvme_transfer_mode or "gds").strip().lower()
    if nvme_transfer_mode not in {"gds", "cpu_staging"}:
        raise ValueError("nvme_transfer_mode must be 'gds' or 'cpu_staging'")
    hidden_cpu_offload_tiebreak_ms = max(0.0, float(hidden_cpu_offload_tiebreak_ms))
    hidden_nvme_offload_tiebreak_ms = max(0.0, float(hidden_nvme_offload_tiebreak_ms))
    use_overlap_aware_offload = (
        d2h_window_capacity_bytes is not None
        or h2d_window_capacity_bytes is not None
    )
    use_nvme_overlap_aware_offload = (
        nvme_write_window_capacity_bytes is not None
        or nvme_read_window_capacity_bytes is not None
    )
    if use_overlap_aware_offload:
        if d2h_window_capacity_bytes is None or h2d_window_capacity_bytes is None:
            raise ValueError("D2H and H2D window capacities must be provided together")
        if len(d2h_window_capacity_bytes) != num_layers:
            raise ValueError("d2h_window_capacity_bytes length must equal num_layers")
        if len(h2d_window_capacity_bytes) != num_layers:
            raise ValueError("h2d_window_capacity_bytes length must equal num_layers")
        if mandatory_d2h_window_bytes is None:
            mandatory_d2h_window_bytes = [0] * num_layers
        if mandatory_h2d_window_bytes is None:
            mandatory_h2d_window_bytes = [0] * num_layers
        if len(mandatory_d2h_window_bytes) != num_layers:
            raise ValueError("mandatory_d2h_window_bytes length must equal num_layers")
        if len(mandatory_h2d_window_bytes) != num_layers:
            raise ValueError("mandatory_h2d_window_bytes length must equal num_layers")
        if d2h_bandwidth_gbps <= 0 or h2d_bandwidth_gbps <= 0:
            raise ValueError("D2H and H2D bandwidths must be positive")
    if use_nvme_overlap_aware_offload:
        if nvme_write_window_capacity_bytes is None or nvme_read_window_capacity_bytes is None:
            raise ValueError("NVMe write and read window capacities must be provided together")
        if len(nvme_write_window_capacity_bytes) != num_layers:
            raise ValueError("nvme_write_window_capacity_bytes length must equal num_layers")
        if len(nvme_read_window_capacity_bytes) != num_layers:
            raise ValueError("nvme_read_window_capacity_bytes length must equal num_layers")
        if nvme_write_bandwidth_gbps <= 0 or nvme_read_bandwidth_gbps <= 0:
            raise ValueError("NVMe read and write bandwidths must be positive")
    min_required = 2 * activation_bytes
    if activation_budget_bytes < min_required:
        raise ValueError(
            f"activation budget too small: need at least {min_required} bytes "
            f"for boundaries 0 and {num_layers}, got {activation_budget_bytes}"
        )

    try:
        from pyscipopt import Model, quicksum
    except ImportError as exc:
        raise ImportError("pyscipopt is required for LAZY-Train schedule solving") from exc

    costs = [float(c) for c in layer_recompute_costs]
    prefix = [0.0]
    for c in costs:
        prefix.append(prefix[-1] + c)

    def interval_recompute_cost(s: int, e: int) -> float:
        if skip_block_tail_recompute:
            if e <= s + 1:
                return 0.0
            # Recompute layers s..e-2. Layer e-1 output is not consumed.
            return prefix[e - 1] - prefix[s]
        return prefix[e] - prefix[s]

    intervals = [
        (s, e)
        for s in range(num_layers)
        for e in range(s + 1, min(num_layers, s + max_segment_layers) + 1)
    ]

    model = Model("lazy_train_activation_schedule")
    model.hideOutput()
    if time_limit_sec > 0:
        model.setRealParam("limits/time", float(time_limit_sec))
    if mip_gap > 0:
        model.setRealParam("limits/gap", float(mip_gap))

    edge = {(s, e): model.addVar(vtype="B", name=f"edge_{s}_{e}") for s, e in intervals}
    checkpoint = {
        i: model.addVar(vtype="B", name=f"checkpoint_{i}")
        for i in range(num_layers + 1)
    }
    gpu_checkpoint = {
        i: model.addVar(vtype="B", name=f"gpu_checkpoint_{i}")
        for i in range(num_layers + 1)
    }
    cpu_offload = {
        i: model.addVar(vtype="B", name=f"cpu_offload_{i}")
        for i in range(num_layers + 1)
    }
    nvme_offload = {
        i: model.addVar(vtype="B", name=f"nvme_offload_{i}")
        for i in range(num_layers + 1)
    }

    model.addCons(checkpoint[0] == 1)
    model.addCons(checkpoint[num_layers] == 1)
    model.addCons(gpu_checkpoint[0] == 1)
    model.addCons(gpu_checkpoint[num_layers] == 1)
    model.addCons(cpu_offload[0] == 0)
    model.addCons(cpu_offload[num_layers] == 0)
    model.addCons(nvme_offload[0] == 0)
    model.addCons(nvme_offload[num_layers] == 0)

    for i in range(num_layers + 1):
        model.addCons(checkpoint[i] == gpu_checkpoint[i] + cpu_offload[i] + nvme_offload[i])
        if not allow_cpu_offload:
            model.addCons(cpu_offload[i] == 0)
        if not allow_nvme_offload:
            model.addCons(nvme_offload[i] == 0)

        incoming = quicksum(edge[s, e] for s, e in intervals if e == i)
        outgoing = quicksum(edge[s, e] for s, e in intervals if s == i)
        if i == 0:
            model.addCons(outgoing == 1)
            model.addCons(incoming == 0)
        elif i == num_layers:
            model.addCons(incoming == 1)
            model.addCons(outgoing == 0)
        else:
            model.addCons(incoming == checkpoint[i])
            model.addCons(outgoing == checkpoint[i])

    for s, e in locked_edge_set:
        model.addCons(edge[s, e] == 1)
    for i in locked_gpu_checkpoint_set:
        model.addCons(gpu_checkpoint[i] == 1)

    model.addCons(
        quicksum(gpu_checkpoint[i] * activation_bytes for i in range(num_layers + 1))
        <= activation_budget_bytes
    )
    if cpu_activation_budget_bytes is not None:
        model.addCons(
            quicksum(cpu_offload[i] * activation_bytes for i in range(num_layers + 1))
            <= cpu_activation_budget_bytes
        )
    if nvme_activation_budget_bytes is not None:
        model.addCons(
            quicksum(nvme_offload[i] * activation_bytes for i in range(num_layers + 1))
            <= nvme_activation_budget_bytes
        )

    objective = (
        quicksum(interval_recompute_cost(s, e) * edge[s, e] for s, e in intervals)
        + checkpoint_penalty * quicksum(checkpoint[i] for i in range(num_layers + 1))
    )

    d2h_assignment = {}
    h2d_assignment = {}
    d2h_exposed = {}
    h2d_exposed = {}
    base_d2h_exposed_bytes = []
    base_h2d_exposed_bytes = []
    if use_overlap_aware_offload:
        base_d2h_exposed_bytes = [
            max(0, int(mandatory_d2h_window_bytes[w]) - int(d2h_window_capacity_bytes[w]))
            for w in range(num_layers)
        ]
        base_h2d_exposed_bytes = [
            max(0, int(mandatory_h2d_window_bytes[w]) - int(h2d_window_capacity_bytes[w]))
            for w in range(num_layers)
        ]
        for i in range(1, num_layers):
            for w in range(i, num_layers):
                d2h_assignment[i, w] = model.addVar(
                    vtype="C", lb=0.0, name=f"d2h_offload_bytes_{i}_{w}"
                )
                h2d_assignment[i, w] = model.addVar(
                    vtype="C", lb=0.0, name=f"h2d_reload_bytes_{i}_{w}"
                )
            model.addCons(
                quicksum(d2h_assignment[i, w] for w in range(i, num_layers))
                == (cpu_offload[i] + nvme_offload[i]) * activation_bytes
            )
            model.addCons(
                quicksum(h2d_assignment[i, w] for w in range(i, num_layers))
                == (cpu_offload[i] + nvme_offload[i]) * activation_bytes
            )

        for w in range(num_layers):
            d2h_exposed[w] = model.addVar(vtype="C", lb=0.0, name=f"d2h_exposed_{w}")
            h2d_exposed[w] = model.addVar(vtype="C", lb=0.0, name=f"h2d_exposed_{w}")
            d2h_window_bytes = quicksum(
                d2h_assignment[i, w]
                for i in range(1, w + 1)
                if (i, w) in d2h_assignment
            )
            h2d_window_bytes = quicksum(
                h2d_assignment[i, w]
                for i in range(1, w + 1)
                if (i, w) in h2d_assignment
            )
            model.addCons(
                d2h_window_bytes + int(mandatory_d2h_window_bytes[w])
                <= int(d2h_window_capacity_bytes[w]) + d2h_exposed[w]
            )
            model.addCons(
                h2d_window_bytes + int(mandatory_h2d_window_bytes[w])
                <= int(h2d_window_capacity_bytes[w]) + h2d_exposed[w]
            )

        objective += (
            quicksum(
                d2h_exposed[w] - base_d2h_exposed_bytes[w]
                for w in range(num_layers)
            )
            / (d2h_bandwidth_gbps * 1e9)
            * 1000.0
        )
        objective += (
            quicksum(
                h2d_exposed[w] - base_h2d_exposed_bytes[w]
                for w in range(num_layers)
            )
            / (h2d_bandwidth_gbps * 1e9)
            * 1000.0
        )
    else:
        objective += float(cpu_offload_cost) * quicksum(
            cpu_offload[i] for i in range(num_layers + 1)
        )
        objective += float(nvme_offload_cost) * quicksum(
            nvme_offload[i] for i in range(num_layers + 1)
        )

    nvme_write_assignment = {}
    nvme_read_assignment = {}
    nvme_write_exposed = {}
    nvme_read_exposed = {}
    if use_nvme_overlap_aware_offload:
        for i in range(1, num_layers):
            for w in range(i, num_layers):
                nvme_write_assignment[i, w] = model.addVar(
                    vtype="C", lb=0.0, name=f"nvme_write_bytes_{i}_{w}"
                )
                nvme_read_assignment[i, w] = model.addVar(
                    vtype="C", lb=0.0, name=f"nvme_read_bytes_{i}_{w}"
                )
            model.addCons(
                quicksum(nvme_write_assignment[i, w] for w in range(i, num_layers))
                == nvme_offload[i] * activation_bytes
            )
            model.addCons(
                quicksum(nvme_read_assignment[i, w] for w in range(i, num_layers))
                == nvme_offload[i] * activation_bytes
            )

        for w in range(num_layers):
            nvme_write_exposed[w] = model.addVar(
                vtype="C", lb=0.0, name=f"nvme_write_exposed_{w}"
            )
            nvme_read_exposed[w] = model.addVar(
                vtype="C", lb=0.0, name=f"nvme_read_exposed_{w}"
            )
            nvme_write_window_bytes = quicksum(
                nvme_write_assignment[i, w]
                for i in range(1, w + 1)
                if (i, w) in nvme_write_assignment
            )
            nvme_read_window_bytes = quicksum(
                nvme_read_assignment[i, w]
                for i in range(1, w + 1)
                if (i, w) in nvme_read_assignment
            )
            model.addCons(
                nvme_write_window_bytes
                <= int(nvme_write_window_capacity_bytes[w]) + nvme_write_exposed[w]
            )
            model.addCons(
                nvme_read_window_bytes
                <= int(nvme_read_window_capacity_bytes[w]) + nvme_read_exposed[w]
            )

        objective += (
            quicksum(nvme_write_exposed[w] for w in range(num_layers))
            / (nvme_write_bandwidth_gbps * 1e9)
            * 1000.0
        )
        objective += (
            quicksum(nvme_read_exposed[w] for w in range(num_layers))
            / (nvme_read_bandwidth_gbps * 1e9)
            * 1000.0
        )
    elif use_overlap_aware_offload:
        objective += float(nvme_offload_cost) * quicksum(
            nvme_offload[i] for i in range(num_layers + 1)
        )

    if hidden_cpu_offload_tiebreak_ms:
        objective += hidden_cpu_offload_tiebreak_ms * quicksum(
            cpu_offload[i] for i in range(num_layers + 1)
        )
    if hidden_nvme_offload_tiebreak_ms:
        objective += hidden_nvme_offload_tiebreak_ms * quicksum(
            nvme_offload[i] for i in range(num_layers + 1)
        )
    if reference_edge_set and reference_edge_tiebreak_ms:
        objective += reference_edge_tiebreak_ms * quicksum(
            edge[s, e]
            for s, e in intervals
            if (s, e) not in reference_edge_set
        )

    model.setObjective(
        objective,
        "minimize",
    )
    model.optimize()

    status = str(model.getStatus())
    if status not in {"optimal", "timelimit", "gaplimit", "bestsollimit"}:
        raise RuntimeError(f"LAZY schedule solve failed with SCIP status {status}")
    if model.getNSols() <= 0:
        raise RuntimeError(f"LAZY schedule solve produced no solution, SCIP status {status}")

    chosen_edges = [
        (s, e)
        for s, e in intervals
        if model.getVal(edge[s, e]) > 0.5
    ]
    chosen_edges.sort()
    checkpoints = [0]
    cur = 0
    edge_by_start = {s: e for s, e in chosen_edges}
    while cur < num_layers:
        if cur not in edge_by_start:
            raise RuntimeError(f"invalid SCIP path: missing edge from {cur}")
        cur = edge_by_start[cur]
        checkpoints.append(cur)

    checkpoints = _validate_checkpoints(num_layers, checkpoints)
    gpu_checkpoints = [
        i for i in range(num_layers + 1)
        if model.getVal(gpu_checkpoint[i]) > 0.5
    ]
    cpu_offload_checkpoints = [
        i for i in range(num_layers + 1)
        if model.getVal(cpu_offload[i]) > 0.5
    ]
    nvme_offload_checkpoints = [
        i for i in range(num_layers + 1)
        if model.getVal(nvme_offload[i]) > 0.5
    ]
    gpu_checkpoint_set = set(gpu_checkpoints)
    cpu_offload_set = set(cpu_offload_checkpoints)
    nvme_offload_set = set(nvme_offload_checkpoints)
    activation_policy = {
        str(i): (
            CHECKPOINT_GPU if i in gpu_checkpoint_set
            else OFFLOAD_CPU if i in cpu_offload_set
            else OFFLOAD_NVME if i in nvme_offload_set
            else RECOMPUTE
        )
        for i in range(num_layers + 1)
    }
    activation_policy = _validate_activation_policy(
        num_layers,
        checkpoints,
        activation_policy,
    )

    d2h_exposed_bytes = []
    h2d_exposed_bytes = []
    d2h_assignments = []
    h2d_assignments = []
    exposed_activation_comm_ms = 0.0
    incremental_d2h_exposed_bytes = []
    incremental_h2d_exposed_bytes = []
    mandatory_exposed_comm_ms = 0.0
    if use_overlap_aware_offload:
        d2h_exposed_bytes = [
            float(model.getVal(d2h_exposed[w])) for w in range(num_layers)
        ]
        h2d_exposed_bytes = [
            float(model.getVal(h2d_exposed[w])) for w in range(num_layers)
        ]
        incremental_d2h_exposed_bytes = [
            max(0.0, d2h_exposed_bytes[w] - base_d2h_exposed_bytes[w])
            for w in range(num_layers)
        ]
        incremental_h2d_exposed_bytes = [
            max(0.0, h2d_exposed_bytes[w] - base_h2d_exposed_bytes[w])
            for w in range(num_layers)
        ]
        d2h_assignments = [
            {"boundary": i, "window": w, "bytes": float(model.getVal(var))}
            for (i, w), var in d2h_assignment.items()
            if model.getVal(var) > 0.5
        ]
        h2d_assignments = [
            {"boundary": i, "window": w, "bytes": float(model.getVal(var))}
            for (i, w), var in h2d_assignment.items()
            if model.getVal(var) > 0.5
        ]
        exposed_activation_comm_ms = (
            sum(incremental_d2h_exposed_bytes) / (d2h_bandwidth_gbps * 1e9) * 1000.0
            + sum(incremental_h2d_exposed_bytes) / (h2d_bandwidth_gbps * 1e9) * 1000.0
        )
        mandatory_exposed_comm_ms = (
            sum(base_d2h_exposed_bytes) / (d2h_bandwidth_gbps * 1e9) * 1000.0
            + sum(base_h2d_exposed_bytes) / (h2d_bandwidth_gbps * 1e9) * 1000.0
        )

    nvme_write_exposed_bytes = []
    nvme_read_exposed_bytes = []
    incremental_nvme_write_exposed_bytes = []
    incremental_nvme_read_exposed_bytes = []
    nvme_write_assignments = []
    nvme_read_assignments = []
    exposed_nvme_comm_ms = 0.0
    if use_nvme_overlap_aware_offload:
        nvme_write_exposed_bytes = [
            float(model.getVal(nvme_write_exposed[w])) for w in range(num_layers)
        ]
        nvme_read_exposed_bytes = [
            float(model.getVal(nvme_read_exposed[w])) for w in range(num_layers)
        ]
        incremental_nvme_write_exposed_bytes = list(nvme_write_exposed_bytes)
        incremental_nvme_read_exposed_bytes = list(nvme_read_exposed_bytes)
        nvme_write_assignments = [
            {"boundary": i, "window": w, "bytes": float(model.getVal(var))}
            for (i, w), var in nvme_write_assignment.items()
            if model.getVal(var) > 0.5
        ]
        nvme_read_assignments = [
            {"boundary": i, "window": w, "bytes": float(model.getVal(var))}
            for (i, w), var in nvme_read_assignment.items()
            if model.getVal(var) > 0.5
        ]
        exposed_nvme_comm_ms = (
            sum(incremental_nvme_write_exposed_bytes)
            / (nvme_write_bandwidth_gbps * 1e9)
            * 1000.0
            + sum(incremental_nvme_read_exposed_bytes)
            / (nvme_read_bandwidth_gbps * 1e9)
            * 1000.0
        )

    return LazyTrainSchedule(
        version=2 if allow_nvme_offload or nvme_offload_checkpoints else 1,
        num_layers=num_layers,
        checkpoints=checkpoints,
        skip_block_tail_recompute=skip_block_tail_recompute,
        activation_policy=activation_policy,
        objective_value=float(model.getObjVal()),
        metadata={
            "solver": "pyscipopt",
            "scip_status": status,
            "activation_bytes": activation_bytes,
            "activation_budget_bytes": activation_budget_bytes,
            "cpu_activation_budget_bytes": cpu_activation_budget_bytes,
            "nvme_activation_budget_bytes": nvme_activation_budget_bytes,
            "allow_cpu_offload": allow_cpu_offload,
            "allow_nvme_offload": allow_nvme_offload,
            "cpu_offload_cost": cpu_offload_cost,
            "nvme_offload_cost": nvme_offload_cost,
            "hidden_cpu_offload_tiebreak_ms": hidden_cpu_offload_tiebreak_ms,
            "hidden_nvme_offload_tiebreak_ms": hidden_nvme_offload_tiebreak_ms,
            "reference_edges": [list(item) for item in sorted(reference_edge_set)],
            "reference_edge_tiebreak_ms": reference_edge_tiebreak_ms,
            "locked_edges": [list(item) for item in sorted(locked_edge_set)],
            "locked_gpu_checkpoints": sorted(locked_gpu_checkpoint_set),
            "overlap_aware_offload": use_overlap_aware_offload,
            "nvme_overlap_aware_offload": use_nvme_overlap_aware_offload,
            "d2h_bandwidth_gbps": d2h_bandwidth_gbps,
            "h2d_bandwidth_gbps": h2d_bandwidth_gbps,
            "nvme_write_bandwidth_gbps": nvme_write_bandwidth_gbps,
            "nvme_read_bandwidth_gbps": nvme_read_bandwidth_gbps,
            "nvme_transfer_mode": nvme_transfer_mode,
            "nvme_pcie_path": (
                "gpu_nvme_direct_dma"
                if nvme_transfer_mode == "gds"
                else "gpu_cpu_staging_then_cpu_nvme"
            ),
            "d2h_window_capacity_bytes": (
                list(d2h_window_capacity_bytes) if d2h_window_capacity_bytes is not None else None
            ),
            "h2d_window_capacity_bytes": (
                list(h2d_window_capacity_bytes) if h2d_window_capacity_bytes is not None else None
            ),
            "nvme_write_window_capacity_bytes": (
                list(nvme_write_window_capacity_bytes)
                if nvme_write_window_capacity_bytes is not None
                else None
            ),
            "nvme_read_window_capacity_bytes": (
                list(nvme_read_window_capacity_bytes)
                if nvme_read_window_capacity_bytes is not None
                else None
            ),
            "mandatory_d2h_window_bytes": (
                list(mandatory_d2h_window_bytes) if mandatory_d2h_window_bytes is not None else None
            ),
            "mandatory_h2d_window_bytes": (
                list(mandatory_h2d_window_bytes) if mandatory_h2d_window_bytes is not None else None
            ),
            "mandatory_d2h_total_bytes": (
                sum(mandatory_d2h_window_bytes) if mandatory_d2h_window_bytes is not None else 0
            ),
            "mandatory_h2d_total_bytes": (
                sum(mandatory_h2d_window_bytes) if mandatory_h2d_window_bytes is not None else 0
            ),
            "base_d2h_exposed_bytes": base_d2h_exposed_bytes,
            "base_h2d_exposed_bytes": base_h2d_exposed_bytes,
            "d2h_exposed_bytes": d2h_exposed_bytes,
            "h2d_exposed_bytes": h2d_exposed_bytes,
            "incremental_d2h_exposed_bytes": incremental_d2h_exposed_bytes,
            "incremental_h2d_exposed_bytes": incremental_h2d_exposed_bytes,
            "d2h_assignments": d2h_assignments,
            "h2d_assignments": h2d_assignments,
            "exposed_activation_comm_ms": exposed_activation_comm_ms,
            "mandatory_exposed_comm_ms": mandatory_exposed_comm_ms,
            "nvme_write_exposed_bytes": nvme_write_exposed_bytes,
            "nvme_read_exposed_bytes": nvme_read_exposed_bytes,
            "incremental_nvme_write_exposed_bytes": incremental_nvme_write_exposed_bytes,
            "incremental_nvme_read_exposed_bytes": incremental_nvme_read_exposed_bytes,
            "nvme_write_assignments": nvme_write_assignments,
            "nvme_read_assignments": nvme_read_assignments,
            "exposed_nvme_comm_ms": exposed_nvme_comm_ms,
            "skip_block_tail_recompute": skip_block_tail_recompute,
            "max_segment_layers": max_segment_layers,
            "checkpoint_penalty": checkpoint_penalty,
            "num_checkpoints": len(checkpoints),
            "num_gpu_checkpoints": len(gpu_checkpoints),
            "num_cpu_offload_checkpoints": len(cpu_offload_checkpoints),
            "num_nvme_offload_checkpoints": len(nvme_offload_checkpoints),
            "num_blocks": len(checkpoints) - 1,
            "gpu_checkpoints": gpu_checkpoints,
            "cpu_offload_checkpoints": cpu_offload_checkpoints,
            "nvme_offload_checkpoints": nvme_offload_checkpoints,
            "selected_edges": chosen_edges,
        },
    )


def save_lazy_train_schedule(schedule: LazyTrainSchedule, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": schedule.version,
        "num_layers": schedule.num_layers,
        "checkpoints": schedule.checkpoints,
        "skip_block_tail_recompute": schedule.skip_block_tail_recompute,
        "activation_policy": schedule.activation_policy,
        "objective_value": schedule.objective_value,
        "metadata": schedule.metadata,
    }
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
