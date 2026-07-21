"""Tests for the LAZY-Train resource estimator CLI helpers."""

from types import SimpleNamespace

from scripts.estimate_lazy_train_plan import (
    EstimateOptions,
    estimate_static_gpu_bytes,
    estimate_with_auto_batch,
    load_config_for_estimator,
)


def make_tiny_config():
    return SimpleNamespace(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=4,
        vocab_size=32,
        tie_word_embeddings=True,
    )


def test_estimator_shrinks_batch_until_gpu_activation_budget_fits():
    config = make_tiny_config()
    static_gpu_bytes = estimate_static_gpu_bytes(
        config,
        dtype_bytes=2,
        layer_group_count=1,
        runtime_overhead_gb=0.0,
    )
    per_sample_activation_bytes = 16 * config.hidden_size * 2
    peak_cap_bytes = static_gpu_bytes + 2 * per_sample_activation_bytes * 2 + 100

    result = estimate_with_auto_batch(
        config,
        EstimateOptions(
            batch_size=4,
            min_batch_size=1,
            max_seq_len=16,
            dtype_bytes=2,
            gpu_memory_gb=1.0,
            peak_cap_gb=peak_cap_bytes / 1024**3,
            cpu_memory_budget_gb=1.0,
            cpu_extra_overhead_gb=0.0,
            gpu_runtime_overhead_gb=0.0,
            time_limit_sec=5.0,
        ),
    )

    assert result.feasible
    assert result.batch_size == 2
    assert result.schedule is not None
    assert result.summary["num_gpu_checkpoints"] >= 2


def test_estimator_reports_cpu_base_memory_infeasible_before_batch_search():
    config = make_tiny_config()

    result = estimate_with_auto_batch(
        config,
        EstimateOptions(
            batch_size=4,
            min_batch_size=1,
            max_seq_len=16,
            dtype_bytes=2,
            gpu_memory_gb=1.0,
            peak_cap_gb=0.5,
            cpu_memory_budget_gb=0.000001,
            cpu_extra_overhead_gb=0.0,
            gpu_runtime_overhead_gb=0.0,
            time_limit_sec=5.0,
        ),
    )

    assert not result.feasible
    assert result.reason == "cpu_base_exceeds_budget"
    assert result.batch_size is None
    assert result.summary["suggestion"] == "increase_cpu_memory_or_reduce_optimizer_state"


def test_load_config_for_estimator_falls_back_to_local_json(tmp_path):
    model_dir = tmp_path / "unknown_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        """
{
  "model_type": "unknown_lazy_test",
  "hidden_size": 8,
  "intermediate_size": 16,
  "num_attention_heads": 2,
  "num_hidden_layers": 4,
  "vocab_size": 32,
  "tie_word_embeddings": true
}
""".strip(),
        encoding="utf-8",
    )

    config = load_config_for_estimator(str(model_dir), trust_remote_code=False)

    assert config.hidden_size == 8
    assert config.num_hidden_layers == 4
