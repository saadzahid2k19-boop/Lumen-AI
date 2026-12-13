"""Lumen AI's features in one place, shared by the web API (api.py) and the MCP server (mcp_server.py).

- feed:      a personal feed from the stories someone clicked (the recommender's user encoder + exploration)
- clickbait: how clickbait a headline is (the fine-tuned RoBERTa spotter; needs the trained model on this computer)
- rewrite:   a plain headline written from the article (Gemini; needs a key)
- search:    find stories by words (TF-IDF, light and fast)

It reads the same files as the online demo (frontend/public/data), so the API, the MCP server and the web page
all give the same feed for the same clicks.
"""
import json
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from lumen import gemini, user_encoder
from lumen.config import DEMO, MODELS, gemini_key
from lumen.explore import build_feed

HISTORY = 30  # the fine-tuned recommender reads the last 30 clicks
REWRITE = """You rewrite clickbait news headlines as plain, informative headlines, like Artifact's headline rewriter.
Use ONLY facts stated in the article text given. Say what actually happened, who and what, in at most 15 words.
No teasers, no questions, no hype words, no exclamation marks. If no article text is given, write a neutral
headline from the original without adding facts. Reply with the headline only."""


class Unavailable(Exception):
    """A feature that needs something this computer doesn't have (the trained spotter, a Gemini key)."""


class Lumen:
    def __init__(self, folder=DEMO):
        data = json.loads((folder / "articles.json").read_text(encoding="utf-8"))
        self.articles, self.topics, self.source = data["articles"], data["topics"], data.get("source", "")
        self.vectors = np.fromfile(folder / "vectors.bin", dtype="<f4").reshape(len(self.articles), data["dim"])
        self.encoder = user_encoder.load(folder / "user_encoder.bin", folder / "user_encoder.json")
        self.topic = np.array([a["topic"] for a in self.articles])
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.words = self.tfidf.fit_transform([f"{a['post']} {a['title']} {a['lede']}" for a in self.articles])
        self._spotter = None

    # ----- stories -----
    def card(self, i, **extra):
        a = self.articles[i]
        keep = ("i", "post", "title", "lede", "topic", "subtopic", "clickbait", "rewrite", "rewrite_clickbait")
        return {**{k: a[k] for k in keep if k in a}, **extra}

    def article(self, i):
        if not 0 <= i < len(self.articles):
            raise ValueError(f"No story {i}: stories are numbered 0 to {len(self.articles) - 1}.")
        return self.card(i)

    def _clicks(self, clicks):
        out = []
        for c in clicks:
            if not isinstance(c, int) or not 0 <= c < len(self.articles):
                raise ValueError(f"No story {c}: stories are numbered 0 to {len(self.articles) - 1}.")
            if c not in out:
                out.append(c)
        return out[-HISTORY:]

    # ----- the recommender -----
    def taste(self, clicks):
        return user_encoder.user_vector(self.encoder, self.vectors[clicks])

    def feed(self, clicks=(), explore=0.2, size=10, seed=None):
        """Stories for someone who clicked `clicks` (story numbers, oldest first). `explore` (0 to 0.5) is the
        share of the feed kept for topics they don't usually read, like Artifact's 10-20%."""
        if not 0 <= explore <= 0.5:
            raise ValueError("explore must be between 0 and 0.5")
        clicks = self._clicks(list(clicks))
        scores = self.vectors @ self.taste(clicks)
        unread = np.setdiff1d(np.arange(len(self.articles)), clicks)
        rng = np.random.default_rng(seed)
        picks, explored = build_feed(scores[unread], self.topic[unread], set(self.topic[clicks]), explore, rng, size=size)
        out = []
        for p in picks:
            i = int(unread[p])
            because = None
            if clicks and p not in explored:  # the story they read that's closest to this one
                because = int(clicks[int(np.argmax(self.vectors[clicks] @ self.vectors[i]))])
            out.append(self.card(i, score=round(float(scores[i]), 4), explored=p in explored, because=because))
        return {"clicks": clicks, "explore": explore, "topics_read": sorted(set(self.topic[clicks])), "stories": out}

    # ----- clickbait -----
    def spotter(self):
        if self._spotter is None:
            folder = MODELS / "clickbait"
            if not (folder / "config.json").exists():
                raise Unavailable("The clickbait spotter isn't on this computer: run \"Train clickbait.bat\" first.")
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._spotter = (AutoTokenizer.from_pretrained(folder),
                             AutoModelForSequenceClassification.from_pretrained(folder).to(device).eval(), device)
        return self._spotter

    def clickbait(self, headline):
        headline = " ".join(str(headline).split())
        if not headline:
            raise ValueError("Give a headline to check.")
        tokenizer, model, device = self.spotter()  # checks the model is here before loading PyTorch
        import torch
        started = time.time()
        with torch.no_grad():
            tokens = tokenizer([headline], truncation=True, max_length=64, return_tensors="pt").to(device)
            score = float(torch.sigmoid(model(**tokens).logits.float())[0, 0])
        verdict = "clickbait" if score >= 0.5 else "not clickbait"
        return {"headline": headline, "clickbait": round(score, 3), "verdict": verdict,
                "milliseconds": round(1000 * (time.time() - started), 1)}

    # ----- rewriting -----
    def rewrite(self, headline, article_text=""):
        headline = " ".join(str(headline).split())
        if not headline:
            raise ValueError("Give a headline to rewrite.")
        if not gemini_key():
            raise Unavailable("Rewriting needs a Gemini key in config.json.")
        prompt = f"HEADLINE: {headline}\nARTICLE: {' '.join(str(article_text).split())[:3000] or '(none given)'}"
        reply = gemini.generate([{"role": "user", "parts": [{"text": prompt}]}], system=REWRITE, temperature=0.0,
                                thinking={"thinkingLevel": "minimal"}, timeout=30)
        text = gemini.text_of(reply).strip().strip('"').strip()
        return {"original": headline, "rewrite": text, "model": gemini.model_name()}

    # ----- search -----
    def search(self, query, k=10):
        query = " ".join(str(query).split())
        if len(query) < 2:
            raise ValueError("Search for at least 2 letters.")
        sims = (self.words @ self.tfidf.transform([query]).T).toarray()[:, 0]
        top = [int(i) for i in np.argsort(-sims)[:k] if sims[i] > 0]
        return {"query": query, "stories": [self.card(i, match=round(float(sims[i]), 3)) for i in top]}

    def overview(self):
        flagged = [a for a in self.articles if a["clickbait"] >= 0.5]
        return {"stories": len(self.articles), "topics": {t: int((self.topic == t).sum()) for t in self.topics},
                "clickbait_flagged": len(flagged), "rewritten": sum("rewrite" in a for a in flagged),
                "source": self.source}
