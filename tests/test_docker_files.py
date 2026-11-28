"""The API container must use the same package versions as the rest of the project (Checklist task 09).

The frozen model bundles are pickled with scikit-learn and LightGBM; loading them with other versions can fail or
change scores, so requirements-api.txt must pin exactly what requirements.txt pins.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pins(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, version = line.split("==")
            out[name.strip().lower()] = version.strip()
    return out


def test_api_pins_match_project_pins():
    api, main = pins(ROOT / "requirements-api.txt"), pins(ROOT / "requirements.txt")
    assert api, "requirements-api.txt pins nothing"
    for name, version in api.items():
        assert name in main, f"{name} is in requirements-api.txt but not in requirements.txt"
        assert main[name] == version, f"{name}: API pins {version}, project pins {main[name]}"


def test_dockerfile_copies_what_the_api_loads():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    for folder in ("configs/", "features/", "scripts/", "serving/", "models/"):
        assert f"COPY {folder}" in text, f"Dockerfile does not copy {folder}"
    assert "requirements-api.txt" in text
