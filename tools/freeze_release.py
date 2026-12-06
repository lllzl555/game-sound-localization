"""Create and verify a local version snapshot, including this PC's runtime/data."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = ("sound_capture", "sound_display", "sound_localization", "tools", "tests", "docs",
               "data", "models", "settings", "recordings", "analysis", "test-results", ".venv")
CACHES = {"__pycache__", ".pytest_cache", ".git"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def project_version(root):
    value = (root / "VERSION").read_text(encoding="utf-8").strip()
    tree = ast.parse((root / "sound_capture/__init__.py").read_text(encoding="utf-8"))
    module_version = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets))
    if module_version != value:
        raise ValueError("VERSION 与程序版本不一致")
    return value


def snapshot_files(root):
    files = [path for path in root.iterdir() if path.is_file() and path.suffix not in {".pyc", ".pyo"}]
    excluded = [{"path": name, "reason": "volatile state or generated version-control/cache data"}
                for name in (".git", "logs", "releases", "__pycache__", ".pytest_cache")]
    unfinished = set()
    for metadata in (root / "recordings").glob("*/session.json"):
        if not json.loads(metadata.read_text(encoding="utf-8")).get("complete"):
            unfinished.add(metadata.parent)
            excluded.append({"path": metadata.parent.relative_to(root).as_posix(), "reason": "unfinished recording"})
    for name in DIRECTORIES:
        directory = root / name
        if not directory.exists():
            continue
        for current, dirs, names in os.walk(directory, followlinks=False):
            current = Path(current)
            dirs[:] = sorted(d for d in dirs if d not in CACHES and current / d not in unfinished)
            for entry in [*(current / d for d in dirs), *(current / n for n in names)]:
                if entry.is_symlink() or entry.is_junction():
                    raise ValueError(f"快照不复制外部链接：{entry}")
            files.extend(current / name for name in names if Path(name).suffix not in {".pyc", ".pyo"})
    return sorted(files, key=lambda path: path.relative_to(root).as_posix()), excluded


def test_summary(root, release_version):
    path = root / f"test-results/v{release_version}.xml"
    if not path.exists():
        return None
    suites = ET.parse(path).getroot()
    suites = [suites] if suites.tag == "testsuite" else suites.findall("testsuite")
    result = {key: sum(int(suite.get(key, 0)) for suite in suites) for key in ("tests", "failures", "errors", "skipped")}
    result["report"] = path.relative_to(root).as_posix()
    return result


def verify_snapshot(folder):
    folder = Path(folder).resolve()
    manifest = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = (folder / item["path"]).resolve()
        if not path.is_relative_to(folder):
            raise ValueError("清单路径超出快照目录")
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"文件校验失败：{item['path']}")
    if project_version(folder) != manifest["version"]:
        raise ValueError("快照版本与清单不一致")
    return {"status": "verified", "version": manifest["version"], "files": len(manifest["files"]),
            "bytes": sum(item["bytes"] for item in manifest["files"])}


def create_snapshot(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"已有快照，不覆盖：{output}")
    if output == root or root.is_relative_to(output):
        raise ValueError("快照目标不能是源目录或其父目录")
    release_version = project_version(root)
    files, excluded = snapshot_files(root)
    total = sum(path.stat().st_size for path in files)
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < total + 100_000_000:
        raise OSError("磁盘剩余空间不足")
    staging = output.with_name(output.name + ".staging-" + uuid.uuid4().hex[:8])
    staging.mkdir()
    entries, copied, next_progress = [], 0, 128 * 1024 * 1024
    for source in files:
        relative = source.relative_to(root)
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        before = source.stat()
        digest = hashlib.sha256()
        with source.open("rb") as reader, destination.open("xb") as writer:
            while block := reader.read(1024 * 1024):
                writer.write(block)
                digest.update(block)
                copied += len(block)
                if copied >= next_progress:
                    print(f"Copied {copied / 1024**2:.0f} / {total / 1024**2:.0f} MiB", flush=True)
                    next_progress = copied + 128 * 1024 * 1024
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"归档时源文件发生变化，保留临时快照待检查：{source}")
        shutil.copystat(source, destination)
        entries.append({"path": relative.as_posix(), "bytes": after.st_size, "sha256": digest.hexdigest()})
    commit = None
    if (root / ".git").exists():
        def git(*args):
            return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
        commit = git("rev-parse", "HEAD")
        tag = "v" + release_version
        if git("rev-parse", tag + "^{commit}") != commit or git("status", "--porcelain"):
            raise ValueError("需先提交源文件并将发布标签指向当前提交")
        bundle = staging / "source-history.bundle"
        git("bundle", "create", str(bundle), tag)
        entries.append({"path": bundle.name, "bytes": bundle.stat().st_size, "sha256": sha256(bundle)})
    packages = {}
    for name in ("capture-system-or-process-audio", "comtypes", "numpy", "soundfile", "h5py", "scipy", "pytest"):
        try:
            packages[name] = package_version(name)
        except PackageNotFoundError:
            packages[name] = None
    manifest = {"schema_version": 1, "version": release_version,
                "created_utc": datetime.now(timezone.utc).isoformat(), "source_directory": str(root),
                "git_commit": commit, "tests": test_summary(root, release_version),
                "environment": {"python": platform.python_version(), "platform": platform.platform(),
                                "base_python": sys.base_prefix, "packages": packages,
                                "runtime_note": "Included .venv is a local backup; the base Python installation is external."},
                "excluded": excluded, "files": entries}
    (staging / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    result = verify_snapshot(staging)
    staging.rename(output)
    return {**result, "directory": str(output), "git_commit": commit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("output", type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = create_snapshot(ROOT, args.output) if args.command == "create" else verify_snapshot(args.folder)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
