"""Stage 3, step 1: a clickbait spotter, fine-tuned on the laptop GPU.

1. Downloads the Webis Clickbait Corpus 2017 (about 1.1 GB, once) and splits it: 80% to learn from, 20% to test
   (posts about the same article always stay on the same side). A tenth of the learning part picks the best round.
2. Baselines: always "not clickbait"; a classic word-counting model (TF-IDF + logistic regression)
3. Fine-tunes RoBERTa-base (125M numbers) to predict the five raters' average score
4. Scores: accuracy, precision, recall, F1 for clickbait, AUC, and mean squared error against the raters' average
   (the Clickbait Challenge's main measure); speed per headline on the GPU and on the processor
5. Runs the spotter over all 65,000 MIND headlines: how much of the news is clickbait, and do readers click it more?

Saves results/clickbait_results.json, results/clickbait_test_predictions.jsonl (for the Gemini comparison) and the
model in models/clickbait/.   Run:  python train_clickbait.py   (or "Train clickbait.bat"). About 10-20 minutes.
"""
import json
import sys
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from lumen.clickbait import download, load, scores, split
from lumen.config import MODELS, RESULTS

BASE_MODEL = "roberta-base"
EPOCHS, BATCH, LR, MAX_TOKENS = 3, 32, 2e-5, 64
OUT = MODELS / "clickbait"


@torch.no_grad()
def predict(model, tokenizer, texts, device, batch=256):
    model.eval()
    out = []
    for i in range(0, len(texts), batch):
        tokens = tokenizer(texts[i:i + batch], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(**tokens).logits.squeeze(-1)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out)


def main():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    RESULTS.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    print("1. Getting the Webis Clickbait Corpus (about 1.1 GB, once)...")
    download()
    posts = load()
    learn, test = split(posts)
    rng = np.random.default_rng(1)
    pick = set(rng.choice(len(learn), size=len(learn) // 10, replace=False))
    train = [p for i, p in enumerate(learn) if i not in pick]
    valid = [p for i, p in enumerate(learn) if i in pick]
    share = np.mean([p["clickbait"] for p in posts])
    print(f"   {len(posts):,} rated posts ({100 * share:.1f}% clickbait by majority): train {len(train):,}, "
          f"choose {len(valid):,}, test {len(test):,}")

    print("2. Baselines...")
    y_test, r_test = [p["clickbait"] for p in test], [p["score"] for p in test]
    base = {"always_not_clickbait": scores(y_test, r_test, np.zeros(len(test)))}
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    words = tfidf.fit_transform([p["text"] for p in train])
    logistic = LogisticRegression(max_iter=2000, C=4.0).fit(words, [p["clickbait"] for p in train])
    base["tfidf_logistic_regression"] = scores(y_test, r_test, logistic.predict_proba(tfidf.transform([p["text"] for p in test]))[:, 1])
    for name, s in base.items():
        print(f"   {name:26} accuracy {s['accuracy']:.3f}  F1 {s['f1']:.3f}")

    print(f"3. Fine-tuning {BASE_MODEL} on the GPU...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=1).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(train) + BATCH - 1) // BATCH)
    schedule = get_linear_schedule_with_warmup(optimiser, int(0.06 * steps), steps)
    texts, targets = [p["text"] for p in train], torch.tensor([p["score"] for p in train])
    curve, best, best_state = [], -1, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        started, total = time.time(), 0.0
        order = torch.randperm(len(train))
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            tokens = tokenizer([texts[j] for j in idx], padding=True, truncation=True, max_length=MAX_TOKENS,
                               return_tensors="pt").to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(**tokens).logits.squeeze(-1)
            # learn the raters' average (0 to 1), not just yes/no: a 0.66 post is "fairly clickbait"
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), targets[idx].to(device))
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            total += loss.item() * len(idx)
        v = scores([p["clickbait"] for p in valid], [p["score"] for p in valid],
                   predict(model, tokenizer, [p["text"] for p in valid], device))
        curve.append({"epoch": epoch, "train_loss": round(total / len(train), 4), "valid_f1": v["f1"],
                      "valid_mse": v["mse_vs_raters"], "seconds": round(time.time() - started)})
        print(f"   round {epoch}: choose-set F1 {v['f1']:.3f}, MSE {v['mse_vs_raters']:.4f} ({curve[-1]['seconds']}s)")
        if v["f1"] > best:
            best, best_state = v["f1"], {k: t.detach().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)

    print("4. Testing on the held-out fifth...")
    probs = predict(model, tokenizer, [p["text"] for p in test], device)
    tuned = scores(y_test, r_test, probs)
    print(f"   fine-tuned RoBERTa         accuracy {tuned['accuracy']:.3f}  F1 {tuned['f1']:.3f}  AUC {tuned['auc']:.3f}")
    sample = [p["text"] for p in test[:1000]]
    torch.cuda.synchronize() if device.type == "cuda" else None
    started = time.time()
    predict(model, tokenizer, sample, device)
    torch.cuda.synchronize() if device.type == "cuda" else None
    gpu_ms = (time.time() - started) / len(sample) * 1000
    cpu_model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=1)
    cpu_model.load_state_dict({k: v.cpu() for k, v in best_state.items()})
    started = time.time()
    predict(cpu_model, tokenizer, sample[:200], torch.device("cpu"), batch=32)
    cpu_ms = (time.time() - started) / 200 * 1000
    print(f"   speed: {gpu_ms:.2f} ms a headline on the GPU, {cpu_ms:.1f} ms on the processor")
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT)
    tokenizer.save_pretrained(OUT)
    with (RESULTS / "clickbait_test_predictions.jsonl").open("w", encoding="utf-8") as f:
        for p, prob in zip(test, probs):
            f.write(json.dumps({"id": p["id"], "text": p["text"], "raters": p["score"], "clickbait": p["clickbait"],
                                "model": round(float(prob), 4), "article_title": p["article_title"],
                                "article_text": p["article_text"][:1500]}, ensure_ascii=False) + "\n")

    print("5. How much of MIND's news is clickbait, and do people click it more?")
    from lumen.data import Mind
    mind = Mind("small")
    titles = mind.news["title"].tolist()
    mind_probs = predict(model, tokenizer, titles, device)
    flag = {nid: bool(p >= 0.5) for nid, p in zip(mind.news["news_id"], mind_probs)}
    shown = {True: 0, False: 0}
    clicks = {True: 0, False: 0}
    for imp in mind.behaviors["dev"]["impressions"]:
        for item in imp.split():
            f = flag.get(item[:-2], False)
            shown[f] += 1
            clicks[f] += item.endswith("-1")
    order = np.argsort(-mind_probs)
    mind_report = {"headlines": len(titles), "clickbait_percent": round(100 * float((mind_probs >= 0.5).mean()), 1),
                   "click_rate_percent_clickbait": round(100 * clicks[True] / max(shown[True], 1), 2),
                   "click_rate_percent_not_clickbait": round(100 * clicks[False] / max(shown[False], 1), 2),
                   "times_shown_clickbait": shown[True], "times_shown_not_clickbait": shown[False],
                   "most_clickbait": [titles[i] for i in order[:12]], "least_clickbait": [titles[i] for i in order[-6:]]}
    print(f"   {mind_report['clickbait_percent']}% of MIND headlines look like clickbait; click rate "
          f"{mind_report['click_rate_percent_clickbait']}% for them vs {mind_report['click_rate_percent_not_clickbait']}% for the rest")

    report = {"data": {"posts": len(posts), "clickbait_percent": round(100 * float(share), 1), "train": len(train),
                       "choose": len(valid), "test": len(test)},
              "baselines": base, "fine_tuned": tuned, "base_model": BASE_MODEL, "training": curve,
              "speed_ms_per_headline": {"gpu": round(gpu_ms, 3), "cpu": round(cpu_ms, 2)},
              "gpu_memory_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
              "mind": mind_report}
    (RESULTS / "clickbait_results.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nDone. Saved results/clickbait_results.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "clickbait_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Tell Claude: the details are in results/clickbait_error.txt")
        sys.exit(1)
