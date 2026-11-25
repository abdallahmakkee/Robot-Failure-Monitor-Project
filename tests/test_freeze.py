"""After the selection memo is signed, the frozen models must not change. Skipped until the freeze exists."""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "configs" / "frozen_model.json"

pytestmark = pytest.mark.skipif(not FROZEN.exists(), reason="no freeze yet")


def test_frozen_model_files_unchanged():
    models = json.loads(FROZEN.read_text(encoding="utf-8"))["models"]
    for key, m in models.items():
        if "file" not in m:
            pytest.fail(f"{key}: {m.get('todo', 'model file missing from the freeze')}")
        path = ROOT / m["file"]
        assert path.exists(), f"{key}: {m['file']} is missing"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == m["sha256"], f"{key}: {m['file']} changed after the freeze"
