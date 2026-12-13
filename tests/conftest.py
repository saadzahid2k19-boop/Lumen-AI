"""Shared setup for the tests. They use the demo's real files (frontend/public/data, small enough to keep in the
repo), but no GPU, no trained clickbait model and no Gemini key, so they run anywhere, GitHub Actions included."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="lumen-tests-"))
os.environ.update(LUMEN_MODELS_DIR=str(TMP / "models"), LUMEN_LOG_DIR=str(TMP / "logs"), GEMINI_API_KEY="test-key")
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from lumen.service import Lumen  # noqa: E402


@pytest.fixture(scope="session")
def lumen():
    return Lumen()


@pytest.fixture
def fake_gemini(monkeypatch):
    """Stands in for Gemini: replies with a fixed headline and remembers what it was asked."""
    from lumen import gemini
    asked = []

    def generate(contents, system="", **kwargs):
        asked.append({"prompt": contents[0]["parts"][0]["text"], "system": system})
        return {"role": "model", "parts": [{"text": '"Council approves new bus lanes on Main Street"'}]}

    monkeypatch.setattr(gemini, "generate", generate)
    monkeypatch.setattr("lumen.service.gemini_key", lambda: "test-key")
    return asked
