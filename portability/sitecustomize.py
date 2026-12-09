"""Only the explicit portable command activates the JSON path adapter."""
import os
if os.environ.get('SOUND_PROJECT_PORTABLE') == '1':
    from path_runtime import install
    install()
