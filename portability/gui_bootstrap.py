"""Self-contained GUI bootstrap, including after explicit UAC elevation."""
from pathlib import Path
import os
import runpy
import sys


def configure(root):
    root = Path(root).resolve()
    runtime = root / 'runtime/python'
    os.environ.update(SOUND_PROJECT_ROOT=str(root), SOUND_PROJECT_PORTABLE='1',
        PYTHONHOME=str(runtime), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
        PYTHONUTF8='1', TCL_LIBRARY=str(runtime / 'tcl/tcl8.6'), TK_LIBRARY=str(runtime / 'tcl/tk8.6'),
        PYTHONPATH=os.pathsep.join(map(str, [root / 'portability', root / '.venv/Lib/site-packages', root])))
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(root / 'portability'), str(root / '.venv/Lib/site-packages'), str(root)]
    from path_runtime import install
    install(root)


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    configure(root)
    sys.argv = [str(root / 'run_capture.py')] + sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name='__main__')
