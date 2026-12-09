"""Read-time JSON path relocation. Original files and their hashes stay intact."""
from __future__ import annotations
import json
import ntpath
from pathlib import Path


def relocate(value, old_roots, new_root):
    if isinstance(value, str):
        normalized = value.replace('\\', '/')
        for old in old_roots:
            prefix = old.replace('\\', '/').rstrip('/')
            if normalized.casefold() == prefix.casefold():
                return str(new_root)
            if normalized.casefold().startswith(prefix.casefold() + '/'):
                # A literal sibling or an escaped path is not project content.
                canonical = ntpath.normpath(normalized).replace('\\', '/')
                if canonical.casefold().startswith(prefix.casefold() + '/'):
                    return str(new_root).replace('\\', '/') + canonical[len(prefix):]
        return value
    if isinstance(value, list):
        return [relocate(item, old_roots, new_root) for item in value]
    if isinstance(value, dict):
        return {relocate(key, old_roots, new_root): relocate(item, old_roots, new_root)
                for key, item in value.items()}
    return value


def install(root=None):
    root = Path(root or Path(__file__).resolve().parents[1]).resolve()
    config = root / '_migration/relocation.json'
    if not config.is_file():
        raise FileNotFoundError('Portable relocation configuration is missing: ' + str(config))
    if getattr(json, '_sound_project_relocated_root', None) == str(root):
        return
    original = json.loads
    settings = original(config.read_text(encoding='utf-8'))
    old_roots = settings['original_project_roots']
    if not old_roots or not all(isinstance(p, str) and ntpath.isabs(p) for p in old_roots):
        raise ValueError('Original project roots must be absolute Windows paths')
    def loads(*args, **kwargs):
        return relocate(original(*args, **kwargs), old_roots, root)
    json.loads = loads
    json._sound_project_relocated_root = str(root)
