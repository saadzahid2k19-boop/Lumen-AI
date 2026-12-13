"""Gets Lumen AI ready for GitHub: makes ../Lumen-AI-github, a clean copy of the project to upload.

What goes in:   the code, tests, the app (frontend) with its demo data and planet maps, Dockerfile, GitHub Actions,
                README, screenshots and the result summaries
What stays out: config.json (your Gemini key), .venv, node_modules, logs, the MIND and clickbait downloads (data/),
                the trained models (models/: 100-500 MB each, over GitHub's limit; the scripts make them again) and the
                7 MB of saved clickbait test predictions

Run:  python prepare_github.py     (or double-click "Prepare for GitHub.bat")
"""
import re
import shutil

from lumen.config import ROOT

CLEAN = ROOT.parent / "Lumen-AI-github"
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "desktop.ini", "Thumbs.db", ".pytest_cache")
FILES = [".gitignore", ".dockerignore", "Dockerfile", "LICENSE", "README.md", "pytest.ini", "requirements.txt",
         "requirements-test.txt", "ci.yml", "check_data.py", "train_recommender.py", "train_finetuned.py",
         "check_exploration.py", "train_clickbait.py", "compare_gemini.py", "build_demo_data.py", "api.py",
         "mcp_server.py", "prepare_github.py"]
FOLDERS = ["lumen", "tests", "screenshots"]
APP = ["index.html", "package.json", "package-lock.json", "tsconfig.json", "vite.config.ts"]
APP_FOLDERS = ["src", "scripts", "public"]
RESULTS = ["data_check.json", "recommender_results.json", "recommender_finetuned_results.json",
           "exploration_results.json", "clickbait_results.json", "gemini_comparison.json", "demo_data.json",
           "mind_files_on_hugging_face.json"]


def main():
    app = ROOT / "frontend"
    needed = [app / "public" / "data" / "articles.json", app / "package-lock.json"]
    missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
    if missing:
        raise SystemExit(f"Missing {missing}: run Build demo data.bat and Start app.bat first.")
    if not (app / "public" / "textures" / "2k_jupiter.jpg").exists():
        print("Note: no planet maps yet (run Start app.bat once). The website will show the drawn planets.")

    print(f"Making the clean GitHub copy in {CLEAN}")
    if CLEAN.exists():
        shutil.rmtree(CLEAN)
    CLEAN.mkdir()
    for name in FILES + [p.name for p in ROOT.glob("*.bat")]:
        if (ROOT / name).exists():
            shutil.copy2(ROOT / name, CLEAN / name)
    for name in FOLDERS:
        if (ROOT / name).exists():
            shutil.copytree(ROOT / name, CLEAN / name, ignore=SKIP)
    (CLEAN / "frontend").mkdir()
    for name in APP:
        shutil.copy2(app / name, CLEAN / "frontend" / name)
    for name in APP_FOLDERS:
        shutil.copytree(app / name, CLEAN / "frontend" / name, ignore=SKIP)
    # GitHub Actions looks for its instructions in .github/workflows/ (kept as ci.yml here: that folder is protected)
    (CLEAN / ".github" / "workflows").mkdir(parents=True)
    shutil.copy2(ROOT / "ci.yml", CLEAN / ".github" / "workflows" / "ci.yml")
    (CLEAN / "results").mkdir()
    for name in RESULTS:
        if (ROOT / "results" / name).exists():
            shutil.copy2(ROOT / "results" / name, CLEAN / "results" / name)

    files = [p for p in CLEAN.rglob("*") if p.is_file()]
    private = [p for p in files if p.name in ("config.json", ".env", "secrets.toml") and "public" not in p.parts
               or {".venv", "logs", "node_modules", "models"} & set(p.parts)]
    if private:
        raise SystemExit(f"Stopped: private or bulky files ended up in the copy: {private}")
    for path in files:  # belt and braces: no key anywhere in the text files
        if path.suffix in (".py", ".json", ".jsonl", ".md", ".toml", ".txt", ".bat", ".yml", ".ts", ".tsx", ".mjs", ".html"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            if re.search("AI" + r"za[0-9A-Za-z_\-]{20,}|hf" + r"_[A-Za-z0-9]{30,}", text):  # Google / Hugging Face keys
                raise SystemExit(f"Stopped: {path.relative_to(CLEAN)} looks like it contains an API key")
    big = [f"{p.relative_to(CLEAN)} ({p.stat().st_size / 1e6:.0f} MB)" for p in files if p.stat().st_size > 50e6]
    if big:
        raise SystemExit(f"Stopped: GitHub refuses files this big: {big}")
    print(f"  {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB, no keys, no .venv, no models")
    print(f"\nDone. Upload the folder {CLEAN} to GitHub.")


if __name__ == "__main__":
    main()
