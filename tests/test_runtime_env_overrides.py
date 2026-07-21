from examples.sft.train import apply_env_runtime_overrides


def test_env_overrides_lazy_schedule_and_nvme_dir(monkeypatch):
    class Config:
        lazy_schedule_path = "/tmp/from-yaml/schedule.json"
        lazy_nvme_offload_dir = "/tmp/from-yaml/nvme"
        lazy_nvme_prefetch_distance = 2

    config = Config()
    monkeypatch.setenv("MEGATRAIN_LAZY_SCHEDULE_PATH", "/tmp/from-env/schedule.json")
    monkeypatch.setenv("MEGATRAIN_LAZY_NVME_OFFLOAD_DIR", "/tmp/from-env/nvme")
    monkeypatch.setenv("MEGATRAIN_LAZY_NVME_PREFETCH_DISTANCE", "0")

    apply_env_runtime_overrides(config)

    assert config.lazy_schedule_path == "/tmp/from-env/schedule.json"
    assert config.lazy_nvme_offload_dir == "/tmp/from-env/nvme"
    assert config.lazy_nvme_prefetch_distance == 0
