import json
from pathlib import Path
import pytest

from portability.path_runtime import relocate
from portability.admin_launch import launch


def test_only_project_paths_change_and_values_and_source_bytes_are_preserved():
    data = {'directory': r'D:\sound_dected\recordings\sample', 'count': 2,
            'angles': [-90, 90], 'hash': 'abc', 'url': 'https://example.com/test',
            'sibling': r'D:\sound_dected_other\file', 'note': '原始录音',
            'escaped': r'D:\sound_dected\..\elsewhere\file'}
    raw = json.dumps(data, ensure_ascii=False)
    moved = relocate(json.JSONDecoder().decode(raw), [r'D:\sound_dected'], Path('new folder'))
    assert moved['directory'].replace('\\', '/') == 'new folder/recordings/sample'
    assert {k:v for k,v in moved.items() if k != 'directory'} == {k:v for k,v in data.items() if k != 'directory'}
    assert json.JSONDecoder().decode(raw) == data
    assert relocate(r'd:/SOUND_DECTED/analysis/x', [r'D:\sound_dected'], Path('new')) == 'new/analysis/x'


def test_portable_admin_launch_uses_bundled_python_and_explicit_uac(tmp_path):
    python = tmp_path / 'runtime/python/pythonw.exe'
    python.parent.mkdir(parents=True); python.touch()
    calls=[]
    launch(tmp_path, lambda *args: calls.append(args) or 33)
    assert calls[0][1]=='runas' and Path(calls[0][2])==python
    assert 'gui_bootstrap.py' in calls[0][3] and '-I' in calls[0][3] and '.venv' not in calls[0][2]
    with pytest.raises(OSError):
        launch(tmp_path, lambda *args: 5)
