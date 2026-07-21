#!/usr/bin/env python3
"""Safely clean LAZY-Train per-run NVMe activation offload directories."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import time
from pathlib import Path
from typing import Iterable, NamedTuple


PID_RE = re.compile(r"pid(\d+)_")


class CleanupResult(NamedTuple):
    path: Path
    action: str
    reason: str
    bytes_removed: int = 0


def _is_direct_child(path: Path, root: Path) -> bool:
    root_resolved = root.resolve(strict=False)
    path_resolved = path.resolve(strict=False)
    return path_resolved.parent == root_resolved and path_resolved != root_resolved


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for entry in path.rglob("*"):
        if entry.is_symlink():
            continue
        try:
            if entry.is_file():
                total += entry.stat().st_size
        except FileNotFoundError:
            continue
    return total


def _iter_pid_candidates(path: Path) -> Iterable[int]:
    for entry in path.rglob("*"):
        match = PID_RE.search(entry.name)
        if match is None:
            continue
        yield int(match.group(1))


def _pid_is_live(pid: int) -> bool:
    try:
        Path("/proc", str(pid)).stat()
    except FileNotFoundError:
        return False
    except PermissionError:
        return True
    return True


def _has_live_pid_files(path: Path) -> bool:
    return any(_pid_is_live(pid) for pid in _iter_pid_candidates(path))


def cleanup_run_dir(
    run_dir: str | Path,
    *,
    root: str | Path,
    execute: bool = False,
    ignore_live_pids: bool = False,
) -> CleanupResult:
    """Clean one per-run offload directory if it is a direct child of root."""
    root_path = Path(root)
    run_path = Path(run_dir)

    if not run_path.exists():
        return CleanupResult(run_path, "skipped", "path does not exist")
    if run_path.is_symlink():
        return CleanupResult(run_path, "skipped", "refusing to clean symlink")
    if not run_path.is_dir():
        return CleanupResult(run_path, "skipped", "path is not a directory")
    if not _is_direct_child(run_path, root_path):
        return CleanupResult(run_path, "skipped", "path is not a direct child of root")
    if not ignore_live_pids and _has_live_pid_files(run_path):
        return CleanupResult(run_path, "skipped", "directory contains files for a live pid")

    size = _dir_size_bytes(run_path)
    if not execute:
        return CleanupResult(run_path, "would_remove", "dry run", size)

    shutil.rmtree(run_path)
    return CleanupResult(run_path, "removed", "removed per-run NVMe offload directory", size)


def cleanup_stale_run_dirs(
    root: str | Path,
    *,
    min_age_seconds: float,
    execute: bool = False,
    exclude_run_dirs: Iterable[str | Path] = (),
) -> list[CleanupResult]:
    """Clean stale direct-child run directories under root."""
    root_path = Path(root)
    if not root_path.exists():
        return []

    excluded = {
        Path(excluded_path).resolve(strict=False)
        for excluded_path in exclude_run_dirs
    }
    now = time.time()
    results: list[CleanupResult] = []
    for child in sorted(root_path.iterdir()):
        if child.resolve(strict=False) in excluded:
            results.append(CleanupResult(child, "skipped", "excluded run directory"))
            continue
        if child.is_symlink():
            results.append(CleanupResult(child, "skipped", "refusing to clean symlink"))
            continue
        if not child.is_dir():
            results.append(CleanupResult(child, "skipped", "path is not a directory"))
            continue
        try:
            age_seconds = now - child.stat().st_mtime
        except FileNotFoundError:
            continue
        if age_seconds < min_age_seconds:
            results.append(CleanupResult(child, "skipped", "directory is newer than min age"))
            continue
        results.append(cleanup_run_dir(child, root=root_path, execute=execute))
    return results


def _format_result(result: CleanupResult) -> str:
    size_gib = result.bytes_removed / 1024**3
    return (
        f"{result.action}\t{size_gib:.3f}GiB\t{result.path}\t"
        f"{result.reason}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="NVMe offload root directory")
    parser.add_argument("--run-dir", help="Clean exactly one per-run directory")
    parser.add_argument(
        "--min-age-hours",
        type=float,
        default=24.0,
        help="Minimum directory age for stale cleanup when --run-dir is not set",
    )
    parser.add_argument(
        "--exclude-run-dir",
        action="append",
        default=[],
        help="Direct-child run directory to skip during stale cleanup; can be repeated",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually remove directories. Without this flag the tool is dry-run only.",
    )
    parser.add_argument(
        "--ignore-live-pids",
        action="store_true",
        help="Allow exact --run-dir cleanup even if activation filenames contain live PIDs.",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.run_dir:
        results = [
            cleanup_run_dir(
                args.run_dir,
                root=args.root,
                execute=args.execute,
                ignore_live_pids=args.ignore_live_pids,
            )
        ]
    else:
        results = cleanup_stale_run_dirs(
            args.root,
            min_age_seconds=args.min_age_hours * 3600,
            execute=args.execute,
            exclude_run_dirs=args.exclude_run_dir,
        )

    if not args.quiet:
        for result in results:
            print(_format_result(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
