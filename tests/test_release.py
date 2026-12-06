import json

import pytest

from tools.freeze_release import create_snapshot, verify_snapshot


def test_freeze_keeps_data_ignores_recursive_outputs_and_detects_changes(tmp_path):
    root = tmp_path / "project"
    (root / "sound_capture").mkdir(parents=True)
    (root / "VERSION").write_text("1.0.0", encoding="utf-8")
    (root / "sound_capture/__init__.py").write_text('__version__ = "1.0.0"', encoding="utf-8")
    for name in ("recordings/complete/audio.wav", "analysis/report.html", "settings/mouse_turn.json",
                 ".venv/pyvenv.cfg", "releases/old/ignored.txt", "sound_capture/__pycache__/ignored.pyc"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"reference")
    unfinished = root / "recordings/unfinished"
    unfinished.mkdir()
    (unfinished / "session.json").write_text(json.dumps({"complete": False}), encoding="utf-8")
    (unfinished / "audio.wav").write_bytes(b"still recording")
    destination = root / "releases/v1.0.0"
    create_snapshot(root, destination)
    assert (destination / "settings/mouse_turn.json").read_bytes() == b"reference"
    assert (destination / "recordings/complete/audio.wav").exists()
    assert (destination / ".venv/pyvenv.cfg").exists()
    assert not (destination / "releases").exists()
    assert not (destination / "recordings/unfinished").exists()
    assert not (destination / "sound_capture/__pycache__").exists()
    assert verify_snapshot(destination)["version"] == "1.0.0"
    with pytest.raises(FileExistsError):
        create_snapshot(root, destination)
    (destination / "analysis/report.html").write_bytes(b"changed")
    with pytest.raises(ValueError, match="校验失败"):
        verify_snapshot(destination)


def test_manifest_cannot_verify_files_outside_snapshot(tmp_path):
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"files": [{"path": "../outside"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="超出"):
        verify_snapshot(tmp_path)
