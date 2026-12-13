"""The Webis Clickbait Corpus 2017: 38,517 tweets from 27 big US news publishers (November 2016 to June 2017), each
rated by five people on a 4-point scale (0, 0.33, 0.66, 1: not clickbait to very clickbait).
Licence CC BY 4.0. The two training releases (about 22,000 rated posts) are public; the official test set is only
available through the challenge's own platform, so the test set here is a held-out fifth of the public data.

Each post comes with the article it links to (title and paragraphs), which the rewriting step uses.
"""
import json
import zipfile

import numpy as np
import requests
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from lumen.config import DATA

FOLDER = DATA / "clickbait"
RECORD = "5530410"
FILES = ["clickbait17-train-170331.zip", "clickbait17-train-170630.zip"]
URLS = ["https://zenodo.org/records/{record}/files/{name}?download=1",
        "https://zenodo.org/record/{record}/files/{name}?download=1"]


def download():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        out = FOLDER / name
        if out.exists() and out.stat().st_size > 1_000_000:
            continue
        problems = []
        for pattern in URLS:
            try:
                with requests.get(pattern.format(record=RECORD, name=name), stream=True, timeout=120) as reply:
                    if reply.status_code != 200:
                        problems.append(str(reply.status_code))
                        continue
                    total, done = int(reply.headers.get("content-length", 0)), 0
                    part = out.with_suffix(".part")
                    with part.open("wb") as f:
                        for chunk in reply.iter_content(1 << 20):
                            f.write(chunk)
                            done += len(chunk)
                            print(f"\r   {name}: {done / 1e6:,.0f}" + (f" of {total / 1e6:,.0f}" if total else "") + " MB", end="")
                    print()
                    part.replace(out)
                    break
            except requests.RequestException as error:
                problems.append(repr(error))
        else:
            raise RuntimeError(f"Couldn't download {name}: {problems}")


def _read_jsonl(z, name):
    # split on real line breaks only: some article texts contain special Unicode line separators that
    # Python's splitlines() would also cut at, breaking a record in the middle
    return [json.loads(line) for line in z.read(name).decode("utf-8").split("\n") if line.strip()]


def load():
    """All rated posts: [{'id', 'text', 'score' (0-1, average of 5 people), 'clickbait' (majority), 'article_title',
    'article_text', 'release'}], without duplicates."""
    posts, seen = [], set()
    for name in FILES:
        with zipfile.ZipFile(FOLDER / name) as z:
            names = z.namelist()
            inst = next(n for n in names if n.endswith("instances.jsonl"))
            truth = next(n for n in names if n.endswith("truth.jsonl"))
            labels = {t["id"]: t for t in _read_jsonl(z, truth)}
            for p in _read_jsonl(z, inst):
                t = labels.get(p["id"])
                text = " ".join(p.get("postText") or []).strip()
                if not t or not text or p["id"] in seen:
                    continue
                seen.add(p["id"])
                posts.append({"id": p["id"], "text": text, "score": float(t["truthMean"]),
                              "clickbait": int(t["truthClass"] == "clickbait"),
                              "article_title": (p.get("targetTitle") or "").strip(),
                              "article_text": " ".join(p.get("targetParagraphs") or [])[:3000],
                              "release": name[18:24]})
    return posts


def split(posts, test_share=0.2, seed=0):
    """Train / test split that keeps every post about the same article on the same side (no peeking)."""
    articles = sorted({p["article_title"].lower() for p in posts})
    rng = np.random.default_rng(seed)
    test_articles = set(rng.choice(articles, size=int(len(articles) * test_share), replace=False))
    train = [p for p in posts if p["article_title"].lower() not in test_articles]
    test = [p for p in posts if p["article_title"].lower() in test_articles]
    return train, test


def scores(labels, raters, probs):
    labels, probs = np.asarray(labels), np.asarray(probs)
    pred = (probs >= 0.5).astype(int)
    return {"accuracy": round(accuracy_score(labels, pred), 4), "precision": round(precision_score(labels, pred, zero_division=0), 4),
            "recall": round(recall_score(labels, pred, zero_division=0), 4), "f1": round(f1_score(labels, pred, zero_division=0), 4),
            "auc": round(roc_auc_score(labels, probs), 4) if len(set(labels)) > 1 else None,
            "mse_vs_raters": round(float(np.mean((probs - np.asarray(raters)) ** 2)), 4)}
