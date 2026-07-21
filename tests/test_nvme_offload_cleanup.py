import importlib.util
import os
import time
from pathlib import Path


def load_cleanup_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "cleanup_lazy_nvme_offload.py"
    spec = importlib.util.spec_from_file_location("cleanup_lazy_nvme_offload", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cleanup_run_dir_removes_only_direct_child_when_executed(tmp_path):
    cleanup = load_cleanup_module()
    root = tmp_path / "nvme_offload"
    run_dir = root / "run_a"
    run_dir.mkdir(parents=True)
    (run_dir / "pid999999_gpu0_boundary1.gds").write_bytes(b"activation")

    result = cleanup.cleanup_run_dir(
        run_dir,
        root=root,
        execute=True,
        ignore_live_pids=True,
    )

    assert result.action == "removed"
    assert not run_dir.exists()
    assert root.exists()


def test_cleanup_run_dir_refuses_root_and_outside_paths(tmp_path):
    cleanup = load_cleanup_module()
    root = tmp_path / "nvme_offload"
    outside = tmp_path / "elsewhere"
    root.mkdir()
    outside.mkdir()

    root_result = cleanup.cleanup_run_dir(root, root=root, execute=True)
    outside_result = cleanup.cleanup_run_dir(outside, root=root, execute=True)

    assert root_result.action == "skipped"
    assert "direct child" in root_result.reason
    assert outside_result.action == "skipped"
    assert "direct child" in outside_result.reason
    assert root.exists()
    assert outside.exists()


def test_cleanup_run_dir_skips_live_pid_files_by_default(tmp_path):
    cleanup = load_cleanup_module()
    root = tmp_path / "nvme_offload"
    run_dir = root / "run_live"
    run_dir.mkdir(parents=True)
    (run_dir / f"pid{os.getpid()}_gpu0_boundary1.gds").write_bytes(b"activation")

    result = cleanup.cleanup_run_dir(run_dir, root=root, execute=True)

    assert result.action == "skipped"
    assert "live pid" in result.reason
    assert run_dir.exists()


def test_cleanup_stale_run_dirs_respects_age_and_live_pid(tmp_path):
    cleanup = load_cleanup_module()
    root = tmp_path / "nvme_offload"
    old_stale = root / "old_stale"
    old_live = root / "old_live"
    fresh = root / "fresh"
    for directory in (old_stale, old_live, fresh):
        directory.mkdir(parents=True)
    (old_stale / "pid999999_gpu0_boundary1.gds").write_bytes(b"activation")
    (old_live / f"pid{os.getpid()}_gpu0_boundary1.gds").write_bytes(b"activation")
    (fresh / "pid999999_gpu0_boundary1.gds").write_bytes(b"activation")

    old_time = time.time() - 48 * 3600
    os.utime(old_stale, (old_time, old_time))
    os.utime(old_live, (old_time, old_time))

    results = cleanup.cleanup_stale_run_dirs(
        root,
        min_age_seconds=24 * 3600,
        execute=True,
    )

    by_path = {result.path.name: result for result in results}
    assert by_path["old_stale"].action == "removed"
    assert by_path["old_live"].action == "skipped"
    assert by_path["fresh"].action == "skipped"
    assert not old_stale.exists()
    assert old_live.exists()
    assert fresh.exists()


def test_cleanup_stale_run_dirs_excludes_current_run_dir(tmp_path):
    cleanup = load_cleanup_module()
    root = tmp_path / "nvme_offload"
    current = root / "current_run"
    stale = root / "stale_run"
    current.mkdir(parents=True)
    stale.mkdir()

    old_time = time.time() - 48 * 3600
    os.utime(current, (old_time, old_time))
    os.utime(stale, (old_time, old_time))

    results = cleanup.cleanup_stale_run_dirs(
        root,
        min_age_seconds=0,
        execute=True,
        exclude_run_dirs=[current],
    )

    by_path = {result.path.name: result for result in results}
    assert by_path["current_run"].action == "skipped"
    assert "excluded" in by_path["current_run"].reason
    assert by_path["stale_run"].action == "removed"
    assert current.exists()
    assert not stale.exists()
