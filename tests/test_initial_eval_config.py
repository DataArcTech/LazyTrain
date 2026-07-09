"""Tests for initial eval-before-training configuration."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infinity.config.yaml_loader import yaml_to_training_config
from examples.sft.train import maybe_run_initial_eval, sample_eval_dataset


def test_eval_initial_config_is_loaded_from_yaml():
    config = yaml_to_training_config(
        {
            "model": {"name": "dummy"},
            "dataset": {"path": "dummy_train"},
            "eval": {
                "path": "dummy_test",
                "initial": True,
                "initial_sample_fraction": 0.1,
                "sample_size": 10000,
            },
        }
    )

    assert config.eval_initial is True
    assert config.eval_initial_sample_fraction == 0.1
    assert config.eval_sample_size == 10000


def test_sample_eval_dataset_uses_fraction_before_training():
    dataset = list(range(101))

    sampled = sample_eval_dataset(
        dataset,
        sample_size=0,
        sample_fraction=0.1,
        seed=7,
        label="Initial eval",
    )

    assert len(sampled) == 10
    assert all(item in dataset for item in sampled)


def test_maybe_run_initial_eval_runs_step_zero_only_when_enabled():
    calls = []

    class Config:
        eval_initial = True

    def fake_run_eval(**kwargs):
        calls.append(kwargs)
        return {"eval_loss": 3.14}

    metrics = maybe_run_initial_eval(
        config=Config(),
        model="model",
        dataloader="eval_dataloader",
        is_vlm=False,
        wandb_run="wandb",
        metrics_file="metrics",
        run_start_time=123.0,
        run_eval_fn=fake_run_eval,
    )

    assert metrics == {"eval_loss": 3.14}
    assert len(calls) == 1
    assert calls[0]["step"] == 0
    assert calls[0]["dataloader"] == "eval_dataloader"


if __name__ == "__main__":
    test_eval_initial_config_is_loaded_from_yaml()
    test_sample_eval_dataset_uses_fraction_before_training()
    test_maybe_run_initial_eval_runs_step_zero_only_when_enabled()
    print("initial eval config tests passed")
