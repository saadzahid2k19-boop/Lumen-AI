"""Where things live, and the settings in config.json (created the first time)."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Each folder can be moved with a setting (the tests will use small made-up data this way)
DATA = Path(os.environ.get("LUMEN_DATA_DIR", ROOT / "data"))        # MIND and other downloads (never uploaded)
MODELS = Path(os.environ.get("LUMEN_MODELS_DIR", ROOT / "models"))  # trained models
LOGS = Path(os.environ.get("LUMEN_LOG_DIR", ROOT / "logs"))         # monitoring
RESULTS = ROOT / "results"                                           # test results and summaries
DEMO = Path(os.environ.get("LUMEN_DEMO_DIR", ROOT / "frontend" / "public" / "data"))  # the app's stories and model files
CONFIG_FILE = ROOT / "config.json"
DEFAULTS = {"gemini_api_key": ""}


def settings():
    if not CONFIG_FILE.exists():
        CONFIG_FILE.write_text(json.dumps(DEFAULTS, indent=2), encoding="utf-8")
    try:
        saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except ValueError:
        saved = {}
    return {**DEFAULTS, **saved}


def gemini_key():
    key = settings().get("gemini_api_key", "").strip()
    return key or os.environ.get("GEMINI_API_KEY", "").strip()
