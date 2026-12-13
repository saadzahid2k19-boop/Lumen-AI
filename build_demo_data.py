"""Stage 4, step 1: everything the online demo needs, worked out once on the laptop.

The demo is a static web page (free hosting, nothing running on a server), so the heavy work happens here:

1. Picks 2,000 news stories for the demo from the clickbait test set (posts the spotter never learned from). These
   come from the Webis Clickbait Corpus, which may be shared (CC BY 4.0). MIND stays on the laptop: its licence is
   for research use, so its headlines are not republished.
2. Gives each story a MIND topic (sports, finance, ...) by looking at the 10 MIND headlines closest in meaning, and
   checks how often that guess is right on MIND headlines whose topic we know.
3. Turns each story into the fine-tuned recommender's 256-number article vector.
4. Exports the user encoder (the part that reads a person's clicks) for the browser, re-writes it in numpy and
   checks it matches PyTorch; saves test cases so the JavaScript version can be checked the same way.
5. Places the stories in 3D (t-SNE): stories the recommender sees as alike end up near each other: the galaxy.
6. Clickbait: the spotter's score for each story; Gemini rewrites the flagged ones from the article (saved, so each
   is only written once), and the spotter re-checks the rewrite.

Writes frontend/public/data/ (articles.json, vectors.bin, user_encoder.bin, user_encoder.json, parity.json) and
results/demo_data.json.   Run:  python build_demo_data.py   (or "Build demo data.bat"). About 10 minutes.
"""
import json
import os
import sys
import time
from collections import Counter

# every model this needs is already downloaded, so don't ask Hugging Face's website about them
# (it was refusing with "429 Too Many Requests")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

from lumen import user_encoder
from lumen.config import DATA, MODELS, RESULTS, ROOT, gemini_key

STORIES, NEIGHBOURS, SEED = 2000, 10, 0
OUT = ROOT / "frontend" / "public" / "data"
REWRITE_CACHE = DATA / "cache" / "rewrites.json"


def lede(text, limit=260):
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "..."


@torch.no_grad()
def bge(model, tokenizer, texts, device, batch=512, max_length=32):
    out = []
    for i in range(0, len(texts), batch):
        t = tokenizer(texts[i:i + batch], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            cls = model(**t).last_hidden_state[:, 0]
        out.append(torch.nn.functional.normalize(cls.float(), dim=-1))
    return torch.cat(out)


def pick_stories():
    posts = [json.loads(line) for line in (RESULTS / "clickbait_test_predictions.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    seen, usable = set(), []
    for p in posts:
        key = p["article_title"].lower().strip()
        if key and key not in seen and len(p["article_text"]) > 200:
            seen.add(key)
            usable.append(p)
    rng = np.random.default_rng(SEED)
    return [usable[i] for i in sorted(rng.choice(len(usable), size=min(STORIES, len(usable)), replace=False))], len(usable)


def assign_topics(mind, stories, device):
    """Each story gets the most common topic among the 10 MIND headlines closest to it in meaning
    (measured with the original bge-small, not the fine-tuned copy)."""
    from lumen.encode import load_text_model
    tokenizer, text_model = load_text_model(device)
    text_model.eval()
    mind_vecs = bge(text_model, tokenizer, mind.news["title"].tolist(), device)
    cats, subs = mind.news["category"].to_numpy(), mind.news["subcategory"].to_numpy()

    def vote(query, skip_self=None):
        sims = query @ mind_vecs.T
        if skip_self is not None:
            sims[torch.arange(len(query), device=query.device), skip_self] = -2  # don't let a MIND headline vote for itself
        near = sims.topk(NEIGHBOURS, dim=1).indices.cpu().numpy()
        out = []
        for row in near:
            cat = Counter(cats[row]).most_common(1)[0][0]
            sub = Counter(s for c, s in zip(cats[row], subs[row]) if c == cat).most_common(1)[0][0]
            out.append((cat, sub))
        return out

    # how good is the guess? try it on 3,000 MIND headlines whose topic we know
    rng = np.random.default_rng(SEED)
    check = rng.choice(len(cats), size=3000, replace=False)
    guessed = vote(mind_vecs[check], skip_self=torch.as_tensor(check, device=device))
    accuracy = float(np.mean([g[0] == c for g, c in zip(guessed, cats[check])]))
    story_vecs = bge(text_model, tokenizer, [s["article_title"] for s in stories], device)
    return vote(story_vecs), accuracy


def load_recommender(mind, device):
    from lumen.encode import load_text_model
    from lumen.model import FineTunedRecommender
    saved = torch.load(MODELS / "recommender_finetuned.pt", map_location=device, weights_only=False)
    tokenizer, text_model = load_text_model(device)
    empty = tokenizer([""], padding="max_length", max_length=32, return_tensors="pt")
    model = FineTunedRecommender(text_model, empty["input_ids"].to(device), empty["attention_mask"].to(device),
                                 mind.news_category, len(mind.categories), train_layers=saved["train_layers"]).to(device)
    model.load_state_dict({k: v for k, v in saved["state"].items() if k not in ("token_ids", "token_mask")}, strict=False)
    model.eval()
    return model, tokenizer, saved["history"]


@torch.no_grad()
def article_vectors(model, tokenizer, texts, cat_ids, device):
    tokens = tokenizer(texts, padding="max_length", truncation=True, max_length=32, return_tensors="pt").to(device)
    out = []
    for i in range(0, len(texts), 256):
        cls = model.text(input_ids=tokens["input_ids"][i:i + 256], attention_mask=tokens["attention_mask"][i:i + 256]).last_hidden_state[:, 0]
        tv = torch.nn.functional.normalize(cls, dim=-1)
        cat = model.category(torch.as_tensor(cat_ids[i:i + 256], device=device))
        out.append(model.news(torch.cat([tv, cat], dim=-1)))
    return torch.cat(out).float()


def parity(model, weights, vectors, history, device, cases=40):
    """Same clicks through PyTorch and through numpy: the answers must match."""
    rng = np.random.default_rng(SEED)
    worst, saved = 0.0, []
    for c in range(cases):
        n = int(rng.integers(0, history + 1))
        ids = rng.choice(len(vectors), size=n, replace=False).tolist()
        clicks = vectors[ids]
        with torch.no_grad():
            t = model.user_from_vectors(torch.as_tensor(clicks, device=device).reshape(1, n, vectors.shape[1]),
                                        torch.zeros(1, n, dtype=torch.bool, device=device))[0].float().cpu().numpy()
        npv = user_encoder.user_vector(weights, clicks)
        worst = max(worst, float(np.abs(t - npv).max()))
        if c < 8:
            top = np.argsort(-(vectors @ t))[:10].tolist()
            saved.append({"clicks": ids, "user": [round(float(x), 6) for x in t], "top10": top})
    return worst, saved


def rewrite(stories, flagged):
    """Gemini writes a plain headline from the article for each flagged story (cached: each is written once)."""
    cache = json.loads(REWRITE_CACHE.read_text(encoding="utf-8")) if REWRITE_CACHE.exists() else {}
    todo = [s for s in flagged if s["id"] not in cache]
    if todo and not gemini_key():
        print("   no Gemini key in config.json: skipping rewrites")
        return cache, 0
    from compare_gemini import REWRITE, call
    for i in range(0, len(todo), 10):
        chunk = todo[i:i + 10]
        prompt = "\n\n".join(f"{n}. POST: {p['text']}\nARTICLE TITLE: {p['article_title']}\nARTICLE: {p['article_text'][:1200]}"
                             for n, p in enumerate(chunk, 1))
        values, _ = call(prompt, REWRITE, {"type": "array", "items": {"type": "string"}})
        for p, r in zip(chunk, list(values) + [""] * len(chunk)):
            if r.strip():
                cache[p["id"]] = r.strip()
        REWRITE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        REWRITE_CACHE.write_text(json.dumps(cache, indent=0, ensure_ascii=False), encoding="utf-8")
        print(f"   rewritten {min(i + 10, len(todo))}/{len(todo)}")
        time.sleep(4)
    return cache, len(todo)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    from lumen.data import Mind

    print("1. Picking the demo stories...")
    stories, usable = pick_stories()
    print(f"   {len(stories):,} stories (from {usable:,} test-set articles with text)")

    print("2. Giving each story a topic from its nearest MIND headlines...")
    mind = Mind("small")
    model, tokenizer, history = load_recommender(mind, device)
    topics, topic_accuracy = assign_topics(mind, stories, device)
    print(f"   checked on 3,000 MIND headlines: right topic {100 * topic_accuracy:.1f}% of the time")
    cat_id = {c: i + 1 for i, c in enumerate(mind.categories)}

    print("3. Article vectors from the fine-tuned recommender...")
    texts = [f"{c} / {s}: {p['article_title']}" for p, (c, s) in zip(stories, topics)]
    vectors = article_vectors(model, tokenizer, texts, np.array([cat_id[c] for c, _ in topics]), device).cpu().numpy().astype(np.float32)
    vectors.astype("<f4").tofile(OUT / "vectors.bin")

    print("4. Exporting the user encoder and checking the numpy copy against PyTorch...")
    weights = user_encoder.from_state(model.state_dict())
    user_encoder.save(weights, OUT / "user_encoder.bin", OUT / "user_encoder.json")
    worst, cases = parity(model, weights, vectors, history, device)
    print(f"   biggest difference over 40 test users: {worst:.2e}")
    if worst > 1e-3:
        raise RuntimeError(f"numpy user encoder doesn't match PyTorch (difference {worst})")
    (OUT / "parity.json").write_text(json.dumps({"history": history, "cases": cases}), encoding="utf-8")

    print("5. Laying the stories out in 3D (t-SNE)...")
    from sklearn.manifold import TSNE
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    xyz = TSNE(n_components=3, perplexity=30, init="pca", metric="cosine", random_state=SEED).fit_transform(unit)
    xyz = (xyz - xyz.mean(0)) / np.abs(xyz - xyz.mean(0)).max() * 60

    print("6. Clickbait scores and Gemini rewrites...")
    flagged = [s for s in stories if s["model"] >= 0.5]
    print(f"   {len(flagged)} of {len(stories)} stories flagged as clickbait")
    rewrites, new = rewrite(stories, flagged)
    from train_clickbait import OUT as SPOTTER, predict
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    spot_tok = AutoTokenizer.from_pretrained(SPOTTER)
    spotter = AutoModelForSequenceClassification.from_pretrained(SPOTTER).to(device)
    have = [s for s in flagged if s["id"] in rewrites]
    after = dict(zip([s["id"] for s in have], predict(spotter, spot_tok, [rewrites[s["id"]] for s in have], device).tolist())) if have else {}

    articles = []
    for i, (s, (c, sub), p) in enumerate(zip(stories, topics, xyz)):
        a = {"i": i, "post": s["text"], "title": s["article_title"], "lede": lede(s["article_text"]), "topic": c,
             "subtopic": sub, "clickbait": round(s["model"], 3), "raters": round(s["raters"], 3),
             "pos": [round(float(v), 2) for v in p]}
        if s["id"] in after:
            a["rewrite"], a["rewrite_clickbait"] = rewrites[s["id"]], round(after[s["id"]], 3)
        articles.append(a)
    data = {"source": "Webis Clickbait Corpus 2017 (Potthast et al.), CC BY 4.0, https://zenodo.org/records/5530410",
            "topics": sorted({c for c, _ in topics}), "dim": int(vectors.shape[1]), "articles": articles}
    (OUT / "articles.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    still = [v for v in after.values() if v >= 0.5]
    summary = {"stories": len(stories), "topic_guess_accuracy_on_mind": round(topic_accuracy, 4),
               "topics": dict(Counter(c for c, _ in topics).most_common()),
               "flagged_clickbait": len(flagged), "rewritten": len(after), "new_gemini_rewrites_this_run": new,
               "rewrites_still_clickbait": len(still),
               "average_clickbait_before": round(float(np.mean([s["model"] for s in have])), 3) if have else None,
               "average_clickbait_after": round(float(np.mean(list(after.values()))), 3) if after else None,
               "user_encoder_numbers": int(sum(w.size for w in weights.values())),
               "numpy_vs_pytorch_biggest_difference": worst,
               "file_sizes_kb": {f.name: round(f.stat().st_size / 1024) for f in sorted(OUT.iterdir())}}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "demo_data.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"   rewrites: clickbait score {summary['average_clickbait_before']} -> {summary['average_clickbait_after']}")
    print("\nDone. Saved frontend/public/data/ and results/demo_data.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "demo_data_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Tell Claude: the details are in results/demo_data_error.txt")
        sys.exit(1)
