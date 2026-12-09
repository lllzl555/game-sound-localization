"""Create a prospective, code-frozen single-recording zero-target check."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import scipy
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def create_capsule(output, arrays, *, previous_ids=(), previous_audio=(), previous_pcm=(), test_fixture=False):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    code = output / 'code'
    hashes = {}
    for directory in ('sound_capture', 'sound_localization', 'sound_display', 'tools'):
        for source in sorted((ROOT / directory).rglob('*.py')):
            relative = source.relative_to(ROOT)
            destination = code / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
            hashes[relative.as_posix()] = digest(destination)
    model = output / 'model.npz'
    with model.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    protocol = dict(schema_version=1, created_at=datetime.now(timezone.utc).isoformat(),
        purpose='Prospective zero-target check; policy fixed before new recording predictions.',
        synthetic_test_fixture=bool(test_fixture), code_directory=str(code), code_sha256=hashes,
        model_file=str(model), model_sha256=digest(model), recording_note_prefix='multi02_background_hold_take1',
        minimum_duration_s=.6 if test_fixture else 10., requested_duration_s=[15, 20],
        previous_session_ids=sorted(set(previous_ids)), previous_audio_sha256=sorted(set(previous_audio)),
        previous_pcm_float32_sha256=sorted(set(previous_pcm)),
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, soundfile=sf.__version__),
        settings=dict(history_upper_bound_ms=1200, audio_gate_dbfs=-65, first_source_cost=.03,
            second_source_cost=.03, current_ms=200, cadence_ms=200),
        primary='Current zero/all singletons plus at most the inferred history pair, with equal .03 costs.',
        reference='Unrestricted current 200ms model at the same frozen costs; no post-test policy selection.',
        label_rule='Requires explicit user/notes confirmation of no active teammates and no other audible players. A filename alone does not establish zero-target truth.',
        input_rule='Complete 48kHz stereo process capture with packets; no prior original session, exact audio bytes or PCM reuse.',
        trial_rule='First opened valid recording is claimed. Different subsequent recordings are refused by this capsule; exact same-input reruns are reproductions.',
        display_preference='Existing approximately 350-650ms fade for recent sounds; no history-driven lifetime extension. Not evaluated here.',
        limitations=['One independent recording, not independent trials per 200ms window.',
            'Hash checks cannot prove that an edited partial excerpt has never appeared in prior material.',
            'Zero-target performance alone does not establish positive-source localization or live readiness.'])
    path = output / 'protocol.json'
    path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
    path.with_suffix('.sha256').write_text(digest(path), encoding='ascii')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-study', type=Path, default=ROOT / 'analysis/20261207_measured_shared_spectral_covariance')
    args = parser.parse_args()
    audit = json.loads((ROOT / 'analysis/20261207_measured_raw_audit/integrity.json').read_text(encoding='utf-8'))
    ids = [r['session'] for r in audit]
    audio_hashes = [r['file_sha256']['audio.wav'] for r in audit]
    pcm_hashes = [r['pcm_float32_sha256'] for r in audit]
    old = json.loads((ROOT / 'models/refined_continuous_20261206.json').read_text(encoding='utf-8'))
    for session in old['training_sessions']:
        ids.append(session)
        path = ROOT / 'recordings' / session / 'audio.wav'
        if path.exists():
            audio_hashes.append(digest(path))
            h = hashlib.sha256()
            for block in sf.blocks(path, blocksize=65536, dtype='float32', always_2d=True):
                h.update(block.tobytes())
            pcm_hashes.append(h.hexdigest())
    with np.load(args.model_study / 'training_profiles.npz', allow_pickle=False) as data:
        arrays = dict(angles=data['angles8'], profiles=data['profiles8'], background=data['background'], frequency_scale=data['frequency_scale'])
    protocol = create_capsule(args.output, arrays, previous_ids=ids, previous_audio=audio_hashes, previous_pcm=pcm_hashes)
    print(json.dumps(dict(protocol=str(protocol), protocol_sha256=digest(protocol)), ensure_ascii=False))


if __name__ == '__main__':
    main()
