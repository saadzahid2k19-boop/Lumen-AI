"""Stage 2: the news recommender, trained in PyTorch on the GPU, compared with simple baselines.

Days (no peeking at the future):  train on 9-13 November, pick the best training round on 14 November,
report on 15 November (MIND's own test day, never used for any choice).

Baselines   random; most popular (clicks counted only on earlier days); same topic as the history;
            headline similarity (the average of the user's clicked headlines vs each candidate)
Model       NRMS-style news + user encoders in lumen/model.py, trained to pick the clicked article out of 5

Saves results/recommender_results.json and models/recommender.pt.
Run:  python train_recommender.py   (or "Train recommender.bat"). About 10-20 minutes on the RTX 5060.
"""
import json
import sys
import time
from collections import Counter

import numpy as np
import torch

from lumen.config import MODELS, RESULTS
from lumen.data import Mind
from lumen.encode import TEXT_MODEL, embed_titles
from lumen.metrics import average
from lumen.model import Recommender

EPOCHS, BATCH, LR = 5, 128, 5e-4
VALID_DAY = 14


def baselines(mind, title_vectors, histories, cands, labels, clicks_before):
    rng = np.random.default_rng(0)
    out = {"random": average(labels, [rng.random(len(c)) for c in cands])}
    popular = Counter(clicks_before)
    out["most_popular"] = average(labels, [np.log1p([popular.get(i, 0) for i in c]) for c in cands])
    cat = mind.news_category
    topic = []
    for h, c in zip(histories, cands):
        seen = Counter(cat[h[h > 0]])
        total = max(sum(seen.values()), 1)
        topic.append(np.array([seen.get(cat[i], 0) / total for i in c]))
    out["same_topic_as_history"] = average(labels, topic)
    similar = []
    for h, c in zip(histories, cands):
        v = title_vectors[h[h > 0]]
        user = v.mean(0) if len(v) else np.zeros(title_vectors.shape[1], dtype=np.float32)
        similar.append(title_vectors[c] @ user)
    out["headline_similarity"] = average(labels, similar)
    return out


@torch.no_grad()
def model_scores(model, histories, cands, device, batch=1024):
    model.eval()
    news = model.encode_news(torch.arange(len(model.news_category), device=device))
    users = torch.cat([model.encode_user(torch.as_tensor(histories[i:i + batch], device=device))
                       for i in range(0, len(histories), batch)])
    return [(news[torch.as_tensor(c, device=device)] @ users[r]).float().cpu().numpy() for r, c in enumerate(cands)]


def clicked(cands, labels):
    return [i for c, l in zip(cands, labels) for i in c[l == 1]]


def main():
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'the processor (slow)'}")
    torch.manual_seed(0)

    print("1. Loading MIND small...")
    mind = Mind("small")
    train = mind.impressions("train", not_day=VALID_DAY)
    valid = mind.impressions("train", day=VALID_DAY)
    test = mind.impressions("dev")
    print(f"   training impressions {len(train[1]):,} (9-13 Nov), choosing {len(valid[1]):,} (14 Nov), "
          f"test {len(test[1]):,} (15 Nov)")

    print(f"2. Turning {len(mind.news):,} headlines into numbers with {TEXT_MODEL} (once, about a minute)...")
    started = time.time()
    titles = embed_titles(mind.texts(), device)
    print(f"   done in {time.time() - started:.0f}s")

    print("3. Baselines on the test day...")
    base = baselines(mind, titles, test[0], test[1], test[2], clicked(train[1], train[2]) + clicked(valid[1], valid[2]))
    for name, r in base.items():
        print(f"   {name:22} AUC {r['auc']:.4f}  MRR {r['mrr']:.4f}  nDCG@10 {r['ndcg@10']:.4f}")

    print("4. Training the recommender...")
    rows, groups = mind.training_samples(train[1], train[2])
    histories = torch.as_tensor(train[0])
    groups = torch.as_tensor(groups)
    rows = torch.as_tensor(rows)
    model = Recommender(titles, mind.news_category, len(mind.categories)).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   {len(rows):,} clicks to learn from, {n_params:,} trainable numbers in the model")
    sub = np.random.default_rng(1).choice(len(valid[1]), size=min(15000, len(valid[1])), replace=False)
    valid_sub = (valid[0][sub], [valid[1][i] for i in sub], [valid[2][i] for i in sub])
    curve, best, best_state = [], -1, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        started, total = time.time(), 0.0
        order = torch.randperm(len(rows))
        for i in range(0, len(order), BATCH):
            batch = order[i:i + BATCH]
            h = histories[rows[batch]].to(device, non_blocking=True)
            c = groups[batch].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(h, c)
            loss = torch.nn.functional.cross_entropy(logits.float(), torch.zeros(len(batch), dtype=torch.long, device=device))
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)
        score = average(valid_sub[2], model_scores(model, *valid_sub[:2], device))
        curve.append({"epoch": epoch, "train_loss": round(total / len(rows), 4), "valid_auc": score["auc"],
                      "valid_ndcg@10": score["ndcg@10"], "seconds": round(time.time() - started, 1)})
        print(f"   round {epoch}: loss {curve[-1]['train_loss']:.4f}, 14 Nov AUC {score['auc']:.4f} "
              f"({curve[-1]['seconds']:.0f}s)")
        if score["auc"] > best:
            best, best_state = score["auc"], {k: v.detach().clone() for k, v in model.state_dict().items()}

    print("5. Testing the best round on 15 November...")
    model.load_state_dict(best_state)
    result = average(test[2], model_scores(model, test[0], test[1], device))
    print(f"   recommender            AUC {result['auc']:.4f}  MRR {result['mrr']:.4f}  nDCG@10 {result['ndcg@10']:.4f}")
    torch.save({"state": best_state, "text_model": TEXT_MODEL, "categories": mind.categories}, MODELS / "recommender.pt")

    report = {"test_day": "2019-11-15 (MIND small dev)", "text_model": TEXT_MODEL, "baselines": base,
              "recommender": result, "training": curve, "best_round": int(np.argmax([c["valid_auc"] for c in curve]) + 1),
              "trainable_numbers": n_params, "clicks_learned_from": int(len(rows)),
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "gpu_memory_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
              "published_reference": "NRMS on MIND small in recent papers: AUC 0.589-0.602 (Simplifying Content-Based Neural News Recommendation, 2023); 0.541 (NewsRecLib, 2023)"}
    (RESULTS / "recommender_results.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("\nDone. Saved results/recommender_results.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "recommender_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Tell Claude: the details are in results/recommender_error.txt")
        sys.exit(1)
