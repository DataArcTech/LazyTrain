"""Training configuration for CPU Master model."""

from dataclasses import dataclass, field
from typing import List
import torch


@dataclass
class CPUMasterConfig:
    """Configuration for CPUMasterModel training.

    Supports any HuggingFace decoder-only model (Llama, Qwen, Mistral, Phi, etc.).

    Args:
        model_name: HuggingFace model identifier (e.g., "meta-llama/Llama-2-7b-hf")
        max_seq_len: Maximum sequence length
        batch_size: Batch size per training step
        gradient_accumulation_steps: Number of steps to accumulate gradients
        num_steps: Total number of training steps
        learning_rate: Learning rate for optimizer
        weight_decay: Weight decay for optimizer
        beta1: Adam beta1 parameter
        beta2: Adam beta2 parameter
        eps: Adam epsilon parameter
        max_grad_norm: Maximum gradient norm for clipping
        device: CUDA device index
        dtype: Data type for GPU computations (bfloat16 or float16)
        seed: Random seed for reproducibility
        log_interval: Steps between logging
        checkpoint_interval: Layers between checkpoints (for gradient checkpointing)
        dataset_path: Path to training dataset
        enable_timing: Enable CUDA timing (adds sync overhead)
        num_grad_slabs: Number of gradient slab buffers (>= 2 * checkpoint_interval recommended)
        lazy_schedule_path: Path to PySCIPOpt-generated LAZY-Train schedule JSON
        lazy_zero_waste_recompute: Skip checkpoint-block recompute whose result is not consumed by backward
        lazy_nvme_offload_dir: Directory used for experimental NVMe activation spills
        lazy_nvme_mode: NVMe activation path: "gds" for cuFile direct IO or "cpu_staging"
        lazy_nvme_prefetch_distance: Backward block lookahead distance for NVMe activation reads
        lazy_nvme_gds_staging: Experimental reusable GPU staging buffer for GDS writes
        attn_implementation: Attention implementation ("flash_attention_2", "sdpa", "eager")
        trust_remote_code: Trust remote code when loading HF models
        system_prompt: Optional system prompt for chat dataset (empty = no system message)
        query_field: Field name for user query in dataset
        response_field: Field name for assistant response in dataset
        template: Optional chat template override for data rendering
    """

    # Model
    model_name: str = "Qwen/Qwen2.5-32B-Instruct"
    device: int = 0
    devices: List[int] = field(default_factory=lambda: [])
    dtype: torch.dtype = torch.bfloat16
    attn_implementation: str = "flash_attention_2"
    trust_remote_code: bool = True

    # Dataset
    dataset_path: str = ""
    dataset_name: str = ""
    dataset_dir: str = "data"
    max_seq_len: int = 1024
    system_prompt: str = ""
    query_field: str = "query"
    response_field: str = "response"
    train_on_prompt: bool = False
    template: str = ""
    enable_thinking: bool = True
    preserve_thinking: bool = False

    # Evaluation
    eval_dataset_path: str = ""
    eval_interval_steps: int = 0
    eval_interval_epoch_fraction: float = 0.0
    eval_batch_size: int = 0
    eval_num_workers: int = 0
    eval_max_batches: int = 0
    eval_sample_size: int = 0
    eval_initial: bool = False
    eval_initial_sample_fraction: float = 0.0
    eval_seed: int = 42

    # VLM
    freeze_vision_encoder: bool = True
    freeze_projector: bool = False

    # Training
    batch_size: int = 96
    gradient_accumulation_steps: int = 1
    num_steps: int = 100
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    skip_nonfinite_grad: bool = True
    nonfinite_grad_abort_after: int = 20
    seed: int = 42

    # Optimizer
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8

    # Memory
    checkpoint_interval: int = 4
    num_grad_slabs: int = 12
    lazy_schedule_path: str = ""
    lazy_zero_waste_recompute: bool = False
    lazy_nvme_offload_dir: str = ""
    lazy_nvme_mode: str = "gds"
    lazy_nvme_prefetch_distance: int = 0
    lazy_nvme_gds_staging: bool = False

    # Logging
    log_interval: int = 1
    enable_timing: bool = True

    def __post_init__(self):
        """Validate configuration after initialization."""
        # Multi-GPU: resolve devices list
        if not self.devices:
            self.devices = [self.device]
        self.world_size = len(self.devices)

        if self.world_size > 1 and self.batch_size % self.world_size != 0 and self.dataset_path != "__verl__":
            raise ValueError(
                f"batch_size ({self.batch_size}) must be divisible by "
                f"world_size ({self.world_size}) for multi-GPU data parallelism"
            )

        if self.num_grad_slabs < 2 * self.checkpoint_interval:
            import warnings
            warnings.warn(
                f"num_grad_slabs ({self.num_grad_slabs}) < 2 * checkpoint_interval "
                f"({2 * self.checkpoint_interval}). This may cause gradient slab starvation."
            )

        if not self.dataset_path and not self.dataset_name:
            raise ValueError("Must specify either dataset_path or dataset_name")

        if self.eval_initial_sample_fraction < 0.0 or self.eval_initial_sample_fraction > 1.0:
            raise ValueError(
                "eval_initial_sample_fraction must be between 0.0 and 1.0, "
                f"got {self.eval_initial_sample_fraction}"
            )

        valid_attn = ("flash_attention_2", "sdpa", "eager")
        if self.attn_implementation not in valid_attn:
            raise ValueError(
                f"attn_implementation must be one of {valid_attn}, "
                f"got '{self.attn_implementation}'"
            )

        from infinity.nvme_gds import validate_nvme_mode

        self.lazy_nvme_mode = validate_nvme_mode(self.lazy_nvme_mode)
