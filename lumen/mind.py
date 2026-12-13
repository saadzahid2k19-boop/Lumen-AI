"""Microsoft's MIND news dataset: downloading it and reading its two main files.

MIND (MIcrosoft News Dataset) holds six weeks of anonymised clicks from Microsoft News in late 2019.
Free for research use under the Microsoft Research License Terms; the data stays on this laptop and is never
uploaded to GitHub.

news.tsv       one line per article: id, category, subcategory, title, abstract, link, entities
behaviors.tsv  one line per "impression" (a moment a user was shown a list of articles):
               impression id, user id, time, the articles the user had clicked before (their history),
               and the articles shown, each marked 1 (clicked) or 0 (not clicked)
"""
import zipfile

import pandas as pd
import requests

from lumen.config import DATA

MIND_DIR = DATA / "mind"
# Microsoft's own download links have been switched off, so MIND comes from the copy on Hugging Face
# (the "Recommenders" organisation; same Microsoft Research License Terms). The old links are kept as a fallback.
HF_REPO = "Recommenders/MIND"
HF_API = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main"
HF_FILE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/"
MIRRORS = ["https://mind201910small.blob.core.windows.net/release/",
           "https://recodatasets.z20.web.core.windows.net/newsrec/"]
FILES = {"small": ["MINDsmall_train.zip", "MINDsmall_dev.zip"],
         "large": ["MINDlarge_train.zip", "MINDlarge_dev.zip", "MINDlarge_test.zip"]}


def download(name, out):
    """Downloads one zip (skipped if already there), trying each mirror in turn."""
    if out.exists() and out.stat().st_size > 1000:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    problems = []
    for base in MIRRORS:
        try:
            with requests.get(base + name, stream=True, timeout=60) as reply:
                if reply.status_code != 200:
                    problems.append(f"{base}: {reply.status_code}")
                    continue
                total = int(reply.headers.get("content-length", 0))
                done = 0
                part = out.with_suffix(".part")
                with part.open("wb") as f:
                    for chunk in reply.iter_content(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if total:
                            print(f"\r   {name}: {done / 1e6:,.0f} of {total / 1e6:,.0f} MB", end="")
                print()
                part.replace(out)
                return out
        except requests.RequestException as error:
            problems.append(f"{base}: {error}")
    raise RuntimeError(f"Couldn't download {name}: " + "; ".join(problems))


def unzip(zip_path, folder):
    if not (folder / "behaviors.tsv").exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(folder)
    return folder


def hf_listing():
    """Every file in the Hugging Face copy (path and size)."""
    files, todo = [], [""]
    while todo:
        folder = todo.pop()
        reply = requests.get(HF_API + (f"/{folder}" if folder else ""), timeout=60)
        reply.raise_for_status()
        for item in reply.json():
            if item["type"] == "directory":
                todo.append(item["path"])
            else:
                files.append({"path": item["path"], "size": item.get("size", 0)})
    return files


def _fetch(url, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as reply:
        reply.raise_for_status()
        total, done = int(reply.headers.get("content-length", 0)), 0
        part = out.with_suffix(out.suffix + ".part")
        with part.open("wb") as f:
            for chunk in reply.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                print(f"\r   {out.name}: {done / 1e6:,.0f}" + (f" of {total / 1e6:,.0f}" if total else "") + " MB", end="")
        print()
        part.replace(out)


def from_hugging_face(size, part, folder, listing):
    """Finds this size and part (e.g. small / train) in the Hugging Face copy, as a zip or as loose files."""
    def match(path):
        p = path.lower()
        return size in p and part in p
    zips = [f for f in listing if f["path"].lower().endswith(".zip") and match(f["path"])]
    if zips:
        name = zips[0]["path"]
        zip_path = MIND_DIR / "zips" / name.split("/")[-1]
        if not (zip_path.exists() and zip_path.stat().st_size > 1000):
            _fetch(HF_FILE + name, zip_path)
        unzip(zip_path, folder)
        # some zips hold an extra folder level
        if not (folder / "behaviors.tsv").exists():
            inner = next(folder.rglob("behaviors.tsv"), None)
            if inner:
                for f in inner.parent.iterdir():
                    f.replace(folder / f.name)
        return folder
    loose = [f for f in listing if match(f["path"]) and f["path"].split("/")[-1] in ("behaviors.tsv", "news.tsv")]
    if len(loose) >= 2:
        for f in loose:
            target = folder / f["path"].split("/")[-1]
            if not target.exists():
                _fetch(HF_FILE + f["path"], target)
        return folder
    raise RuntimeError(f"MIND {size} {part} not found in the Hugging Face copy")


def get(size="small"):
    """Downloads and unzips a MIND size. Returns {'train': folder, 'dev': folder, ...}."""
    folders, listing = {}, None
    for name in FILES[size]:
        part = name.split("_")[1].replace(".zip", "")  # train / dev / test
        folder = MIND_DIR / size / part
        if (folder / "behaviors.tsv").exists():
            folders[part] = folder
            continue
        try:
            listing = listing or hf_listing()
            folders[part] = from_hugging_face(size, part, folder, listing)
        except Exception as hf_problem:
            try:
                folders[part] = unzip(download(name, MIND_DIR / "zips" / name), folder)
            except RuntimeError as old_problem:
                raise RuntimeError(f"Hugging Face: {hf_problem}. Old links: {old_problem}")
    if listing:
        import json
        from lumen.config import RESULTS
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "mind_files_on_hugging_face.json").write_text(json.dumps(listing, indent=1), encoding="utf-8")
    return folders


def read_news(folder):
    cols = ["news_id", "category", "subcategory", "title", "abstract", "url", "title_entities", "abstract_entities"]
    return pd.read_csv(folder / "news.tsv", sep="\t", names=cols, quoting=3, dtype=str).fillna("")


def read_behaviors(folder):
    cols = ["impression_id", "user_id", "time", "history", "impressions"]
    df = pd.read_csv(folder / "behaviors.tsv", sep="\t", names=cols, quoting=3, dtype=str).fillna("")
    df["time"] = pd.to_datetime(df["time"], format="%m/%d/%Y %I:%M:%S %p")
    return df
