"""Stage 2, step 2: the same recommender, but the headline model (bge-small) is fine-tuned while it trains.

In step 1 the headline numbers were fixed: they captured what a headline *means*, not what makes people *click*.
Here the top 4 of bge-small's 12 layers keep learning from the clicks. Same days, same test, same scores, so the
two can be compared fairly (and with the baselines from step 1).

Saves results/recommender_finetuned_results.json and models/recommender_finetuned.pt.
Run:  python train_finetuned.py   (or "Fine-tune recommender.bat"). About 30-60 minutes on the RTX 5060;
it prints progress every few hundred steps.
"""
import json
import sys
import time

import numpy as np
import torch

from lumen.config import MODELS, RESULTS
from lumen.data import Mind
from lumen.encode import TEXT_MODEL, load_text_model
from lumen.metrics import average
from lumen.model import FineTunedRecommender
from train_recommender import VALID_DAY, clicked, model_scores  # noqa: F401  (same helpers as step 1)

EPOCHS, BATCH = 2, 32
HISTORY = 30          # the last 30 clicks (step 1 used 50); keeps each step light enough for 8 GB
LR_TEXT, LR_REST = 2e-5, 5e-4
TRAIN_LAYERS = 4


def main():
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise SystemExit("This step needs the GPU.")
    device = torch.device("cuda")
    torch.manual_seed(0)

    print("1. Loading MIND small and the headline model...")
    mind = Mind("small")
    train = mind.impressions("train", not_day=VALID_DAY)
    valid = mind.impressions("train", day=VALID_DAY)
    test = mind.impressions("dev")
    tokenizer, text_model = load_text_model(device)
    tokens = tokenizer([""] + mind.texts(), padding="max_length", truncation=True, max_length=32, return_tensors="pt")
    model = FineTunedRecommender(text_model, tokens["input_ids"].to(device), tokens["attention_mask"].to(device),
                                 mind.news_category, len(mind.categories), train_layers=TRAIN_LAYERS).to(device)
    text_params = [p for p in model.text.parameters() if p.requires_grad]
    other = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("text.")]
    optimiser = torch.optim.AdamW([{"params": text_params, "lr": LR_TEXT}, {"params": other, "lr": LR_REST}],
                                  weight_decay=0.01)
    learning = sum(p.numel() for p in text_params + other)
    print(f"   {learning:,} numbers learning ({sum(p.numel() for p in text_params):,} of them inside bge-small)")

    rows, groups = mind.training_samples(train[1], train[2])
    histories = torch.as_tensor(train[0][:, -HISTORY:])
    rows, groups = torch.as_tensor(rows), torch.as_tensor(groups)
    steps = (len(rows) + BATCH - 1) // BATCH
    sub = np.random.default_rng(1).choice(len(valid[1]), size=min(15000, len(valid[1])), replace=False)
    valid_sub = (valid[0][sub][:, -HISTORY:], [valid[1][i] for i in sub], [valid[2][i] for i in sub])

    def evaluate(data):
        model.eval()
        model.fill_cache()
        score = average(data[2], model_scores(model, data[0], data[1], device))
        model.cache = None
        return score

    print(f"2. Fine-tuning: {EPOCHS} rounds of {steps:,} steps...")
    curve, best, best_state = [], -1, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        started, total = time.time(), 0.0
        order = torch.randperm(len(rows))
        for step, i in enumerate(range(0, len(order), BATCH), 1):
            batch = order[i:i + BATCH]
            h = histories[rows[batch]].to(device, non_blocking=True)
            c = groups[batch].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(h, c)
            loss = torch.nn.functional.cross_entropy(logits.float(), torch.zeros(len(batch), dtype=torch.long, device=device))
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(text_params + other, 1.0)
            optimiser.step()
            total += loss.item() * len(batch)
            if step % 500 == 0:
                done = time.time() - started
                print(f"   round {epoch}: step {step:,}/{steps:,}, loss {total / (step * BATCH):.4f}, "
                      f"about {done / step * (steps - step) / 60:.0f} min left in this round")
        score = evaluate(valid_sub)
        curve.append({"epoch": epoch, "train_loss": round(total / len(rows), 4), "valid_auc": score["auc"],
                      "valid_ndcg@10": score["ndcg@10"], "minutes": round((time.time() - started) / 60, 1)})
        print(f"   round {epoch} done: 14 Nov AUC {score['auc']:.4f} ({curve[-1]['minutes']} min)")
        if score["auc"] > best:
            best = score["auc"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k != "cache"}

    print("3. Testing the best round on 15 November...")
    model.load_state_dict(best_state)
    result = evaluate((test[0][:, -HISTORY:], test[1], test[2]))
    print(f"   fine-tuned recommender AUC {result['auc']:.4f}  MRR {result['mrr']:.4f}  nDCG@10 {result['ndcg@10']:.4f}")
    torch.save({"state": best_state, "text_model": TEXT_MODEL, "history": HISTORY, "train_layers": TRAIN_LAYERS,
                "categories": mind.categories}, MODELS / "recommender_finetuned.pt")

    step1 = json.loads((RESULTS / "recommender_results.json").read_text(encoding="utf-8")) \
        if (RESULTS / "recommender_results.json").exists() else {}
    report = {"test_day": "2019-11-15 (MIND small dev)", "fine_tuned": result, "training": curve,
              "frozen_headlines_step1": step1.get("recommender"), "baselines_step1": step1.get("baselines"),
              "history_clicks_used": HISTORY, "bge_layers_learning": f"{TRAIN_LAYERS} of 12",
              "numbers_learning": learning, "gpu_memory_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
              "published_reference": "NRMS on MIND small in recent papers: AUC 0.589-0.602 (Simplifying Content-Based Neural News Recommendation, 2023); 0.541 (NewsRecLib, 2023)"}
    (RESULTS / "recommender_finetuned_results.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("\nDone. Saved results/recommender_finetuned_results.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "finetune_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Tell Claude: the details are in results/finetune_error.txt")
        sys.exit(1)
