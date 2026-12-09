import argparse
import hashlib
import json

import numpy as np
import pytest

from tools import analyze_multisource as cli


@pytest.mark.parametrize('changed', ['recordings', 'hrtf'])
def test_export_rejects_changed_study_inputs_before_fitting_or_writing(tmp_path, monkeypatch, changed):
    study = tmp_path / 'study'
    study.mkdir()
    hrtf = tmp_path / 'data/hrtf/mit_kemar_large_pinna.sofa'
    hrtf.parent.mkdir(parents=True)
    hrtf.write_bytes(b'current HRTF')
    info = {'session': 'original'}
    protocol = {'quick': False, 'algorithm': 'spectral_exhaustive_K0_K1_K2',
                'code_sha256': {}, 'samples': [info if changed == 'hrtf' else {'session': 'different'}],
                'hrtf': {'sofa_sha256': hashlib.sha256(b'old HRTF').hexdigest() if changed == 'hrtf' else hashlib.sha256(hrtf.read_bytes()).hexdigest()}}
    (study / 'protocol.json').write_text(json.dumps(protocol), encoding='utf-8')
    for kind in cli.KINDS:
        (study / f'{kind}_audit.json').write_text(json.dumps({'selected_epsilon': .15, 'selected_penalty': .08}), encoding='utf-8')
    monkeypatch.setattr(cli, 'ROOT', tmp_path)
    monkeypatch.setattr(cli, 'collect', lambda root: ([{'kind': 'gun', 'angle_deg': 0}], []))
    monkeypatch.setattr(cli, 'clip', lambda sample: (np.zeros((1, 2)), info))
    monkeypatch.setattr(cli, 'spectrum', lambda audio: np.zeros((1, 1, 2)))
    def forbidden(*args, **kwargs):
        pytest.fail('Changed inputs must be rejected before calibration')
    monkeypatch.setattr(cli, 'calibrated', forbidden)
    model = tmp_path / 'exported.npz'
    with pytest.raises(ValueError, match='研究记录不同'):
        cli.build(argparse.Namespace(study=study, model=model))
    assert not model.exists()
