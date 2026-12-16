import ast
from pathlib import Path

import datarobot_drum


def test_drum_does_not_import_six():
    # six is not a DRUM requirement; python-dateutil 4 no longer installs it (INF-4438)
    offenders = []
    for path in Path(datarobot_drum.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            if any(name == "six" or name.startswith("six.") for name in names):
                offenders.append(f"{path}:{node.lineno}")
    assert not offenders, f"datarobot_drum imports six: {offenders}"
