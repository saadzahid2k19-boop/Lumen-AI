"""Stage 2, step 3: what Artifact's 10-20% exploration costs and buys, using the fine-tuned recommender.

For every test-day impression it builds a 10-story feed with 0%, 10%, 20% and 30% of slots given to topics the
person doesn't usually read, and measures: share of their clicks the feed caught, nDCG@10, how many topics the feed
covers, how much of it is new to them, and how often the explored stories still got clicked.
Saves results/exploration_results.json.   Run:  python check_exploration.py   (or "Check exploration.bat")
"""
import json
import sys

import torch

from lumen.config import MODELS, RESULTS
from lumen.data import Mind
from lumen.encode import load_text_model
from lumen.explore import measure
from lumen.model import FineTunedRecommender
from train_recommender import model_scores


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(MODELS / "recommender_finetuned.pt", map_location=device, weights_only=False)
    history = saved["history"]
    print("1. Loading the data and the fine-tuned recommender...")
    mind = Mind("small")
    test = mind.impressions("dev")
    tokenizer, text_model = load_text_model(device)
    tokens = tokenizer([""] + mind.texts(), padding="max_length", truncation=True, max_length=32, return_tensors="pt")
    model = FineTunedRecommender(text_model, tokens["input_ids"].to(device), tokens["attention_mask"].to(device),
                                 mind.news_category, len(mind.categories), train_layers=saved["train_layers"]).to(device)
    model.load_state_dict(saved["state"])
    model.eval()
    model.fill_cache()
    print("2. Scoring every test-day impression...")
    histories = test[0][:, -history:]
    scores = model_scores(model, histories, test[1], device)
    print("3. Building feeds with 0-30% exploration...")
    result = measure(scores, test[1], test[2], histories, mind.news_category)
    for name, r in result.items():
        print(f"   {name:16} clicks caught {100 * r['clicks_caught']:.1f}%, topics in feed {r['topics_in_feed']:.2f}, "
              f"new to the reader {100 * r['new_topic_share']:.1f}%, explored stories clicked "
              f"{r['explored_click_rate_percent'] if r['explored_click_rate_percent'] is not None else '-'}%")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "exploration_results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("\nDone. Saved results/exploration_results.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "exploration_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Tell Claude: the details are in results/exploration_error.txt")
        sys.exit(1)
