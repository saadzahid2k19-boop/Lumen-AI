"""Stage 3, step 2: the fine-tuned clickbait spotter vs Gemini, then Gemini rewrites the flagged headlines.

1. The same 400 test posts (from the held-out fifth) are rated by both: the fine-tuned RoBERTa (already saved in
   results/clickbait_test_predictions.jsonl) and Gemini 3.1 Flash-Lite, asked to rate like the human raters did
   (0, 0.33, 0.66 or 1), 20 posts per request. Same scores as before, plus speed and cost per 1,000 headlines.
2. Rewriting, Artifact's best-known feature: for posts the spotter flags, Gemini writes a plain headline from the
   article itself. Then the spotter re-rates the rewrite (is it still clickbait?), and we check how many of the
   rewrite's words actually appear in the article (a simple test that it didn't make things up).

Saves results/gemini_comparison.json. Needs your Gemini key in config.json. About 30 Gemini requests.
Run:  python compare_gemini.py   (or "Compare with Gemini.bat")
"""
import json
import re
import sys
import time

import numpy as np

from lumen import gemini
from lumen.config import RESULTS, gemini_key
from lumen.clickbait import scores

SAMPLE, PER_REQUEST, REWRITES = 400, 20, 60
PRICE_IN, PRICE_OUT = 0.25, 1.50  # US$ per million tokens, Gemini 3.1 Flash-Lite (Google, March 2026)
MODEL = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]

RATE = """You rate social media posts from news publishers for clickbait, the way trained human raters did.
Clickbait = a post written to lure clicks by withholding or teasing information (e.g. "You won't believe...",
"This one trick...", vague teasers, exaggeration) instead of saying what the story is.
For each numbered post give one score: 0 (not clickbait), 0.33 (slightly), 0.66 (considerably) or 1 (heavily).
Return only the list of scores, in order."""

REWRITE = """You rewrite clickbait news posts as plain, informative headlines, like Artifact's headline rewriter.
Use ONLY facts stated in the article text given. Say what actually happened, who and what, in at most 15 words.
No teasers, no questions, no hype words, no exclamation marks. If the article text is empty or doesn't say, write
a neutral headline from the post and article title without adding facts."""


def call(prompt, system, schema):
    for attempt in range(3):
        try:
            reply = gemini.generate([{"role": "user", "parts": [{"text": prompt}]}], system=system, json_schema=schema,
                                    temperature=0.0, models=MODEL, thinking={"thinkingLevel": "minimal"}, timeout=60)
            return json.loads(gemini.text_of(reply)), list(gemini.last_calls)
        except gemini.GeminiError as error:
            if "free limit" in str(error) and attempt < 2:
                print("      free limit reached, waiting 65 seconds...")
                time.sleep(65)
                continue
            raise


def words(text):
    stop = set("a an the and or of to in on for with by at from as is are was were be it its this that".split())
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in stop and len(w) > 2]


def main():
    if not gemini_key():
        raise SystemExit("Paste your Gemini key into config.json first (between the quotes after \"gemini_api_key\").")
    posts = [json.loads(line) for line in (RESULTS / "clickbait_test_predictions.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    rng = np.random.default_rng(0)
    sample = [posts[i] for i in rng.choice(len(posts), size=min(SAMPLE, len(posts)), replace=False)]

    print(f"1. Gemini rates {len(sample)} test posts, {PER_REQUEST} per request...")
    gem, calls, started, problems = [], [], time.time(), 0
    schema = {"type": "array", "items": {"type": "number"}}
    for i in range(0, len(sample), PER_REQUEST):
        chunk = sample[i:i + PER_REQUEST]
        prompt = "\n".join(f"{n}. {p['text']}" for n, p in enumerate(chunk, 1))
        values, used = call(prompt, RATE, schema)
        calls += used
        if len(values) != len(chunk):
            problems += 1  # Gemini returned the wrong number of scores; the missing ones count as 0
        values = (list(values) + [0.0] * len(chunk))[:len(chunk)]
        gem += [min(max(float(v), 0.0), 1.0) for v in values]
        print(f"   {i + len(chunk)}/{len(sample)}")
        time.sleep(4)
    gemini_seconds = time.time() - started
    ok = [c for c in calls if c.get("result") == "ok"]
    tokens_in, tokens_out = sum(c.get("tokens_in", 0) for c in ok), sum(c.get("tokens_out", 0) for c in ok)
    labels, raters = [p["clickbait"] for p in sample], [p["raters"] for p in sample]
    result = {
        "posts": len(sample),
        "fine_tuned_roberta": scores(labels, raters, [p["model"] for p in sample]),
        "gemini_3_1_flash_lite": scores(labels, raters, gem),
        "gemini_wrong_length_replies": problems,
        "agreement_percent": round(100 * float(np.mean([(a >= 0.5) == (b >= 0.5) for a, b in zip(gem, [p["model"] for p in sample])])), 1),
        "gemini_cost": {"requests": len(ok), "tokens_in": tokens_in, "tokens_out": tokens_out,
                        "seconds_per_headline": round(gemini_seconds / len(sample), 3),
                        "us_dollars_per_1000_headlines": round(1000 / len(sample) * (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1e6, 4),
                        "note": "paid-tier list price; free tier costs nothing but allows only a limited number of requests a day"},
    }
    for name in ("fine_tuned_roberta", "gemini_3_1_flash_lite"):
        s = result[name]
        print(f"   {name:24} accuracy {s['accuracy']:.3f}  F1 {s['f1']:.3f}  AUC {s['auc']}  MSE {s['mse_vs_raters']:.4f}")

    print("2. Rewriting flagged headlines from the article...")
    flagged = sorted([p for p in posts if p["model"] >= 0.5 and len(p["article_text"]) > 200], key=lambda p: -p["model"])
    pick = [flagged[i] for i in rng.choice(len(flagged), size=min(REWRITES, len(flagged)), replace=False)]
    rewrites = []
    for i in range(0, len(pick), 10):
        chunk = pick[i:i + 10]
        prompt = "\n\n".join(f"{n}. POST: {p['text']}\nARTICLE TITLE: {p['article_title']}\nARTICLE: {p['article_text'][:1200]}"
                             for n, p in enumerate(chunk, 1))
        values, _ = call(prompt, REWRITE, {"type": "array", "items": {"type": "string"}})
        rewrites += (list(values) + [""] * len(chunk))[:len(chunk)]
        time.sleep(4)
    from train_clickbait import OUT, predict
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(OUT)
    model = AutoModelForSequenceClassification.from_pretrained(OUT).to(device)
    after = predict(model, tokenizer, [r or " " for r in rewrites], device)
    grounded = []
    for p, r in zip(pick, rewrites):
        w = words(r)
        source = set(words(p["article_text"] + " " + p["article_title"]))
        grounded.append(np.mean([x in source for x in w]) if w else 0.0)
    examples = [{"original": p["text"], "rewrite": r, "clickbait_before": round(p["model"], 2), "clickbait_after": round(float(a), 2)}
                for p, r, a in zip(pick, rewrites, after)]
    result["rewriting"] = {
        "headlines": len(pick),
        "average_clickbait_before": round(float(np.mean([p["model"] for p in pick])), 3),
        "average_clickbait_after": round(float(np.mean(after)), 3),
        "no_longer_clickbait_percent": round(100 * float(np.mean(after < 0.5)), 1),
        "rewrite_words_found_in_article_percent": round(100 * float(np.mean(grounded)), 1),
        "average_words": round(float(np.mean([len(r.split()) for r in rewrites])), 1),
        "examples": examples[:15],
    }
    r = result["rewriting"]
    print(f"   clickbait score {r['average_clickbait_before']} -> {r['average_clickbait_after']}; "
          f"{r['no_longer_clickbait_percent']}% no longer clickbait; {r['rewrite_words_found_in_article_percent']}% of "
          f"rewrite words appear in the article")
    (RESULTS / "gemini_comparison.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nDone. Saved results/gemini_comparison.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "gemini_comparison_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Tell Claude: the details are in results/gemini_comparison_error.txt")
        sys.exit(1)
