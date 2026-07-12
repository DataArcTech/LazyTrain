"""Configuration module for Infinity training."""

from .training import CPUMasterConfig
from .yaml_loader import (
    get_fast_grad_clip_enabled,
    get_num_workers,
    get_optimizer_8bit_fraction,
    get_optimizer_type,
    load_training_config,
    load_yaml_config,
)

__all__ = [
    "CPUMasterConfig",
    "load_training_config",
    "load_yaml_config",
    "get_fast_grad_clip_enabled",
    "get_optimizer_8bit_fraction",
    "get_optimizer_type",
    "get_num_workers",
]
