from examples.sft.train import get_final_model_dir, should_save_final_model


def test_env_final_model_dir_does_not_enable_export_when_yaml_disables_it(monkeypatch):
    monkeypatch.setenv("MEGATRAIN_FINAL_MODEL_DIR", "/tmp/lazytrain-final")
    yaml_config = {
        "output": {
            "save_final_model": False,
            "final_model_dir": "",
        }
    }

    final_model_dir = get_final_model_dir(yaml_config)

    assert final_model_dir == "/tmp/lazytrain-final"
    assert should_save_final_model(yaml_config, final_model_dir) is False


def test_env_final_model_dir_overrides_path_when_yaml_enables_export(monkeypatch):
    monkeypatch.setenv("MEGATRAIN_FINAL_MODEL_DIR", "/tmp/lazytrain-final")
    yaml_config = {
        "output": {
            "save_final_model": True,
            "final_model_dir": "/tmp/from-yaml",
        }
    }

    final_model_dir = get_final_model_dir(yaml_config)

    assert final_model_dir == "/tmp/lazytrain-final"
    assert should_save_final_model(yaml_config, final_model_dir) is True
