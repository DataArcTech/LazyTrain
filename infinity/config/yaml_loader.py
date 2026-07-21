"""Configuration loading utilities for YAML config files."""

import yaml
import torch
from pathlib import Path
from typing import Dict, Any, Optional
from infinity.config.training import CPUMasterConfig


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.

    Args:
        config_path: Path to YAML configuration file

    Returns:
        Dictionary with configuration values
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return config


def yaml_to_training_config(yaml_config: Dict[str, Any]) -> CPUMasterConfig:
    """Convert YAML config to CPUMasterConfig.

    Args:
        yaml_config: Dictionary loaded from YAML file

    Returns:
        CPUMasterConfig instance
    """
    # Extract sections
    model_cfg = yaml_config.get('model', {})
    dataset_cfg = yaml_config.get('dataset', {})
    training_cfg = yaml_config.get('training', {})
    optimizer_cfg = yaml_config.get('optimizer', {})
    memory_cfg = yaml_config.get('memory', {})
    logging_cfg = yaml_config.get('logging', {})
    eval_cfg = yaml_config.get('eval', {})

    # Convert dtype string to torch.dtype
    dtype_str = model_cfg.get('dtype', 'bfloat16')
    dtype_map = {
        'bfloat16': torch.bfloat16,
        'float16': torch.float16,
        'float32': torch.float32,
    }
    dtype = dtype_map.get(dtype_str, torch.bfloat16)

    # Create CPUMasterConfig
    config = CPUMasterConfig(
        # Model
        model_name=model_cfg.get('name', 'Qwen/Qwen2.5-32B-Instruct'),
        device=model_cfg.get('device', 0),
        dtype=dtype,
        attn_implementation=model_cfg.get('attn_implementation', 'flash_attention_2'),
        trust_remote_code=model_cfg.get('trust_remote_code', True),

        # Dataset
        dataset_path=dataset_cfg.get('path', ''),
        dataset_name=dataset_cfg.get('name', ''),
        dataset_dir=dataset_cfg.get('dataset_dir', 'data'),
        max_seq_len=dataset_cfg.get('max_seq_len', 1024),
        system_prompt=dataset_cfg.get('system_prompt', ''),
        query_field=dataset_cfg.get('query_field', 'query'),
        response_field=dataset_cfg.get('response_field', 'response'),
        train_on_prompt=dataset_cfg.get('train_on_prompt', False),
        template=dataset_cfg.get('template', ''),
        enable_thinking=dataset_cfg.get('enable_thinking', True),
        preserve_thinking=dataset_cfg.get('preserve_thinking', False),
        eval_dataset_path=eval_cfg.get('path', ''),
        eval_interval_steps=eval_cfg.get('interval_steps', 0),
        eval_interval_epoch_fraction=eval_cfg.get('interval_epoch_fraction', 0.0),
        eval_batch_size=eval_cfg.get('batch_size', 0),
        eval_num_workers=eval_cfg.get('num_workers', dataset_cfg.get('num_workers', 2)),
        eval_max_batches=eval_cfg.get('max_batches', 0),
        eval_sample_size=eval_cfg.get('sample_size', 0),
        eval_initial=eval_cfg.get('initial', False),
        eval_initial_sample_fraction=eval_cfg.get('initial_sample_fraction', 0.0),
        eval_seed=eval_cfg.get('seed', training_cfg.get('seed', 42)),

        # VLM
        freeze_vision_encoder=yaml_config.get('vlm', {}).get('freeze_vision_encoder', True),
        freeze_projector=yaml_config.get('vlm', {}).get('freeze_projector', False),

        # Training
        batch_size=training_cfg.get('batch_size', 96),
        gradient_accumulation_steps=training_cfg.get('gradient_accumulation_steps', 1),
        num_steps=training_cfg.get('num_steps', 100),
        learning_rate=training_cfg.get('learning_rate', 1e-5),
        weight_decay=training_cfg.get('weight_decay', 0.01),
        max_grad_norm=training_cfg.get('max_grad_norm', 1.0),
        skip_nonfinite_grad=training_cfg.get('skip_nonfinite_grad', True),
        nonfinite_grad_abort_after=training_cfg.get('nonfinite_grad_abort_after', 20),
        seed=training_cfg.get('seed', 42),

        # Optimizer
        beta1=optimizer_cfg.get('beta1', 0.9),
        beta2=optimizer_cfg.get('beta2', 0.999),
        eps=optimizer_cfg.get('eps', 1e-8),

        # Memory
        checkpoint_interval=memory_cfg.get('checkpoint_interval', 4),
        num_grad_slabs=memory_cfg.get('num_grad_slabs', 12),
        lazy_schedule_path=memory_cfg.get('lazy_schedule_path', ''),
        lazy_zero_waste_recompute=memory_cfg.get('lazy_zero_waste_recompute', False),
        lazy_nvme_offload_dir=memory_cfg.get('lazy_nvme_offload_dir', ''),
        lazy_nvme_mode=memory_cfg.get('lazy_nvme_mode', 'gds'),
        lazy_nvme_prefetch_distance=memory_cfg.get('lazy_nvme_prefetch_distance', 0),
        lazy_nvme_gds_staging=memory_cfg.get('lazy_nvme_gds_staging', False),

        # Logging
        log_interval=logging_cfg.get('log_interval', 1),
        enable_timing=logging_cfg.get('enable_timing', True),
    )

    return config


def load_training_config(config_path: str) -> CPUMasterConfig:
    """Load training configuration from YAML file.

    Args:
        config_path: Path to YAML configuration file

    Returns:
        CPUMasterConfig instance
    """
    yaml_config = load_yaml_config(config_path)
    return yaml_to_training_config(yaml_config)


def get_optimizer_type(yaml_config: Dict[str, Any]) -> str:
    """Get optimizer type from YAML config.

    Returns:
        Optimizer type string ('deepspeed_adam', 'adamw', 'cpu_adamw_8bit', or
        'hybrid_adamw_8bit')
    """
    optimizer_cfg = yaml_config.get('optimizer', {})
    optimizer_type = optimizer_cfg.get('type', 'deepspeed_adam')
    aliases = {
        'adamw_8bit': 'cpu_adamw_8bit',
        'paged_adamw_8bit': 'cpu_adamw_8bit',
        'bnb_adamw_8bit': 'cpu_adamw_8bit',
    }
    return aliases.get(optimizer_type, optimizer_type)


def get_optimizer_8bit_fraction(yaml_config: Dict[str, Any]) -> float:
    """Get the fraction of trainable parameters assigned to 8-bit optimizer state."""
    optimizer_cfg = yaml_config.get('optimizer', {})
    return float(optimizer_cfg.get('eight_bit_fraction', 0.0))


def get_fast_grad_clip_enabled(
    yaml_config: Dict[str, Any],
    optimizer_type: Optional[str] = None,
) -> bool:
    """Return whether the faster foreach grad-clip path is enabled.

    Hybrid 8-bit defaults to the fast clip path because its alpha+ experiment is
    defined as the pair of a small 8-bit slice and faster CPU grad clipping.
    Other optimizers default to the stable reference clip path.
    """
    optimizer_cfg = yaml_config.get('optimizer', {})
    if optimizer_type is None:
        optimizer_type = get_optimizer_type(yaml_config)
    return bool(optimizer_cfg.get('fast_grad_clip', optimizer_type == 'hybrid_adamw_8bit'))


def get_num_workers(yaml_config: Dict[str, Any]) -> int:
    """Get number of DataLoader workers from YAML config.

    Returns:
        Number of workers
    """
    dataset_cfg = yaml_config.get('dataset', {})
    return dataset_cfg.get('num_workers', 2)
