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
        if "todo" in m:
            pytest.fail(f"{key}: {m['todo']}")
        if "deployed" in m and "file" not in m:      # R5: a rule is deployed; its setting and threshold are the freeze
            assert "threshold" in m and "setting" in m, f"{key}: rule {m['deployed']} has no frozen setting/threshold"
            continue
        if "file" not in m:
            pytest.fail(f"{key}: model file missing from the freeze")
        path = ROOT / m["file"]
        assert path.exists(), f"{key}: {m['file']} is missing"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == m["sha256"], f"{key}: {m['file']} changed after the freeze"
