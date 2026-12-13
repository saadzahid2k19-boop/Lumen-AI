"""Turning MIND's files into numbers a model can use.

Every article gets a number (its row in the title table). Each impression becomes: the user's reading history
(the last 50 articles they clicked before, oldest first) and the articles shown, each with 1 = clicked, 0 = skipped.
"""
import numpy as np
import pandas as pd

from lumen.mind import MIND_DIR, read_behaviors, read_news

HISTORY = 50


class Mind:
    def __init__(self, size="small"):
        folders = {p: MIND_DIR / size / p for p in ("train", "dev")}
        news = pd.concat([read_news(f) for f in folders.values()]).drop_duplicates("news_id").reset_index(drop=True)
        self.news = news
        self.index = {nid: i + 1 for i, nid in enumerate(news["news_id"])}  # 0 is kept for "no article"
        self.categories = sorted(news["category"].unique())
        cat_id = {c: i + 1 for i, c in enumerate(self.categories)}
        self.news_category = np.array([0] + [cat_id[c] for c in news["category"]], dtype=np.int64)
        self.behaviors = {p: read_behaviors(f) for p, f in folders.items()}

    def texts(self):
        """What the title encoder reads for each article: topic, subtopic and headline."""
        return [f"{c} / {s}: {t}" for c, s, t in zip(self.news["category"], self.news["subcategory"], self.news["title"])]

    def history_array(self, history_strings):
        out = np.zeros((len(history_strings), HISTORY), dtype=np.int64)
        for row, h in enumerate(history_strings):
            ids = [self.index.get(n, 0) for n in h.split()][-HISTORY:]
            if ids:
                out[row, -len(ids):] = ids  # right-aligned: the most recent click is last
        return out

    def impressions(self, part, day=None, not_day=None):
        """Lists for evaluation: (history array, [candidate index arrays], [label arrays], user ids)."""
        b = self.behaviors[part]
        if day is not None:
            b = b[b["time"].dt.day == day]
        if not_day is not None:
            b = b[b["time"].dt.day != not_day]
        cands, labels = [], []
        for imp in b["impressions"]:
            items = imp.split()
            cands.append(np.array([self.index.get(i[:-2], 0) for i in items], dtype=np.int64))
            labels.append(np.array([int(i[-1]) for i in items], dtype=np.int64))
        return self.history_array(b["history"].tolist()), cands, labels, b["user_id"].tolist()

    def training_samples(self, cands, labels, negatives=4, seed=0):
        """One sample per click: the clicked article plus 4 skipped ones from the same list (the model must
        pick the clicked one). Returns history rows, candidate matrix (click first), and which history row."""
        rng = np.random.default_rng(seed)
        rows, groups = [], []
        for r, (c, l) in enumerate(zip(cands, labels)):
            pos, neg = c[l == 1], c[l == 0]
            if len(neg) == 0:
                continue
            for p in pos:
                pick = rng.choice(neg, size=negatives, replace=len(neg) < negatives)
                groups.append(np.concatenate([[p], pick]))
                rows.append(r)
        return np.array(rows), np.stack(groups)
