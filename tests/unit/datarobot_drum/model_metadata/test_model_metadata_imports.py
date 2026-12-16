import subprocess
import sys


def test_model_metadata_imports_without_six():
    # six is not a DRUM requirement; python-dateutil 4 no longer installs it (INF-4438)
    code = "import sys; sys.modules['six'] = None; import datarobot_drum.drum.model_metadata"
    subprocess.run([sys.executable, "-c", code], check=True)
