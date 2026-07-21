"""Tests for 8-bit optimizer config aliases and scheduler memory metadata."""

from pathlib import Path

import yaml

from scripts.solve_lazy_train_schedule import (
    compute_cpu_activation_budget_bytes,
    estimate_model_param_count,
    estimate_optimizer_state_bytes,
    solve_hybrid_optimizer_fraction,
)
from infinity.config.yaml_loader import (
    get_fast_grad_clip_enabled,
    get_optimizer_8bit_fraction,
    get_optimizer_type,
    yaml_to_training_config,
)


def test_get_optimizer_type_accepts_llamafactory_8bit_aliases():
    assert get_optimizer_type({"optimizer": {"type": "adamw_8bit"}}) == "cpu_adamw_8bit"
    assert get_optimizer_type({"optimizer": {"type": "paged_adamw_8bit"}}) == "cpu_adamw_8bit"
    assert get_optimizer_type({"optimizer": {"type": "hybrid_adamw_8bit"}}) == "hybrid_adamw_8bit"


def test_hybrid_8bit_fast_grad_clip_config_switches_are_public():
    hybrid_cfg = {"optimizer": {"type": "hybrid_adamw_8bit", "eight_bit_fraction": 0.02}}
    disabled_cfg = {
        "optimizer": {
            "type": "hybrid_adamw_8bit",
            "eight_bit_fraction": 0.04,
            "fast_grad_clip": False,
        }
    }
    deepspeed_cfg = {"optimizer": {"type": "deepspeed_adam"}}

    assert get_optimizer_8bit_fraction(hybrid_cfg) == 0.02
    assert get_fast_grad_clip_enabled(hybrid_cfg) is True
    assert get_optimizer_8bit_fraction(disabled_cfg) == 0.04
    assert get_fast_grad_clip_enabled(disabled_cfg) is False
    assert get_optimizer_8bit_fraction(deepspeed_cfg) == 0.0
    assert get_fast_grad_clip_enabled(deepspeed_cfg) is False


def test_lazy_nvme_mode_config_defaults_to_gds_and_accepts_cpu_staging():
    base = {
        "model": {"name": "dummy"},
        "dataset": {"path": "dummy"},
        "memory": {"lazy_nvme_offload_dir": "/tmp/lazytrain-nvme"},
    }
    assert yaml_to_training_config(base).lazy_nvme_mode == "gds"

    cpu_staging = {
        "model": {"name": "dummy"},
        "dataset": {"path": "dummy"},
        "memory": {
            "lazy_nvme_offload_dir": "/tmp/lazytrain-nvme",
            "lazy_nvme_mode": "cpu_staging",
        },
    }
    assert yaml_to_training_config(cpu_staging).lazy_nvme_mode == "cpu_staging"


def test_lazy_nvme_prefetch_distance_defaults_and_can_be_configured():
    base = {
        "model": {"name": "dummy"},
        "dataset": {"path": "dummy"},
        "memory": {},
    }
    assert yaml_to_training_config(base).lazy_nvme_prefetch_distance == 0

    configured = {
        "model": {"name": "dummy"},
        "dataset": {"path": "dummy"},
        "memory": {"lazy_nvme_prefetch_distance": 4},
    }
    assert yaml_to_training_config(configured).lazy_nvme_prefetch_distance == 4


def test_nvme_experiment_config_defaults_to_conservative_no_prefetch():
    config_path = Path("examples/sft/configs/qwen3_6_27b_metamathqa_b72_lazy_peak70_nvme.yaml")
    config = yaml.safe_load(config_path.read_text())

    assert config["memory"]["lazy_nvme_prefetch_distance"] == 0


def test_lazy_nvme_mode_config_rejects_unknown_mode():
    bad = {
        "model": {"name": "dummy"},
        "dataset": {"path": "dummy"},
        "memory": {"lazy_nvme_mode": "silent_cpu_fallback"},
    }

    try:
        yaml_to_training_config(bad)
    except ValueError as exc:
        assert "lazy_nvme_mode" in str(exc)
    else:
        raise AssertionError("unknown lazy_nvme_mode must fail fast")


def test_estimate_model_param_count_includes_embeddings_layers_norm_and_untied_head():
    class TextConfig:
        vocab_size = 11
        hidden_size = 5
        num_hidden_layers = 3
        intermediate_size = 7
        num_attention_heads = 5
        num_key_value_heads = 1
        head_dim = 1
        tie_word_embeddings = False

    # Per layer:
    # q 25 + k 5 + v 5 + o 25 + mlp 3*5*7 + norms 10 = 175
    assert estimate_model_param_count(TextConfig()) == 11 * 5 + 3 * 175 + 5 + 11 * 5


def test_cpu_activation_budget_accounts_for_optimizer_state_mode():
    num_params = 1024
    fp32_budget = compute_cpu_activation_budget_bytes(
        cpu_memory_budget_gb=1.0,
        num_params=num_params,
        param_dtype_bytes=2,
        optimizer_state_mode="fp32_adam",
        optimizer_block_size=256,
    )
    eight_bit_budget = compute_cpu_activation_budget_bytes(
        cpu_memory_budget_gb=1.0,
        num_params=num_params,
        param_dtype_bytes=2,
        optimizer_state_mode="8bit_adam",
        optimizer_block_size=256,
    )

    assert eight_bit_budget > fp32_budget
    assert eight_bit_budget - fp32_budget == (
        estimate_optimizer_state_bytes(num_params, mode="fp32_adam")
        - estimate_optimizer_state_bytes(num_params, mode="8bit_adam", block_size=256)
    )


def test_hybrid_optimizer_state_memory_interpolates_between_fp32_and_8bit():
    num_params = 1024
    fp32_bytes = estimate_optimizer_state_bytes(num_params, mode="fp32_adam")
    eight_bit_bytes = estimate_optimizer_state_bytes(num_params, mode="8bit_adam", block_size=256)
    hybrid_bytes = estimate_optimizer_state_bytes(
        num_params,
        mode="hybrid_8bit_adam",
        block_size=256,
        eight_bit_fraction=0.25,
    )

    assert fp32_bytes > hybrid_bytes > eight_bit_bytes
    assert hybrid_bytes == fp32_bytes - round((fp32_bytes - eight_bit_bytes) * 0.25)


def test_solve_hybrid_optimizer_fraction_maximizes_memory_saving_under_step_budget():
    result = solve_hybrid_optimizer_fraction(
        alpha_step_sec=119.18,
        fast_grad_clip_saving_sec=18.0,
        full_8bit_extra_step_sec=123.0,
        max_fraction=1.0,
    )

    assert 0.14 < result["eight_bit_fraction"] < 0.15
    assert result["estimated_step_sec"] <= 119.18 + 1e-6
