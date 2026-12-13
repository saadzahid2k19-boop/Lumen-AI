"""Stage 1: check the laptop's GPU, download MIND (small) and describe it.

Saves results/data_check.json for Claude to read. Run:  python check_data.py   (or "Check data.bat")
"""
import json
import sys
import time
from collections import Counter

from lumen.config import RESULTS
from lumen.mind import get, read_behaviors, read_news


def check_gpu():
    import torch
    out = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
           "cuda_build": torch.version.cuda}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        out.update(gpu=props.name, memory_gb=round(props.total_memory / 1e9, 1),
                   compute_capability=f"{props.major}.{props.minor}")
        a = torch.randn(4096, 4096, device="cuda")
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(20):
            a @ a
        torch.cuda.synchronize()
        gpu = time.time() - start
        b = torch.randn(4096, 4096)
        start = time.time()
        for _ in range(2):
            b @ b
        cpu = (time.time() - start) * 10  # the same 20 multiplications, estimated from 2
        out.update(gpu_seconds=round(gpu, 3), cpu_seconds_estimate=round(cpu, 2), gpu_speedup=round(cpu / gpu))
    return out


def describe(folders):
    news = {part: read_news(f) for part, f in folders.items()}
    behaviors = {part: read_behaviors(f) for part, f in folders.items()}
    out = {}
    for part, b in behaviors.items():
        shown = b["impressions"].str.split()
        clicks = shown.map(lambda items: sum(i.endswith("-1") for i in items))
        history = b["history"].str.split().map(len)
        out[part] = {
            "articles": len(news[part]), "impressions": len(b), "users": int(b["user_id"].nunique()),
            "first": str(b["time"].min()), "last": str(b["time"].max()),
            "articles_shown_per_impression": {"average": round(float(shown.map(len).mean()), 1),
                                              "max": int(shown.map(len).max())},
            "clicks_per_impression": round(float(clicks.mean()), 2),
            "click_rate_percent": round(100 * float(clicks.sum() / shown.map(len).sum()), 2),
            "history_length": {"average": round(float(history.mean()), 1), "median": int(history.median()),
                               "empty_percent": round(100 * float((history == 0).mean()), 1)},
        }
    train, dev = behaviors["train"], behaviors["dev"]
    train_users = set(train["user_id"])
    clicked_in_train = {i[:-2] for items in train["impressions"].str.split() for i in items if i.endswith("-1")}
    dev_candidates = {i[:-2] for items in dev["impressions"].str.split() for i in items}
    out["new_in_dev"] = {
        "users_never_seen_in_train_percent": round(100 * len(set(dev["user_id"]) - train_users) / dev["user_id"].nunique(), 1),
        "candidate_articles_never_clicked_in_train_percent": round(100 * len(dev_candidates - clicked_in_train) / len(dev_candidates), 1),
    }
    n = news["train"]
    out["categories"] = dict(Counter(n["category"]).most_common(20))
    words = n["title"].str.split().map(len)
    out["title_words"] = {"average": round(float(words.mean()), 1), "max": int(words.max())}
    out["abstract_missing_percent"] = round(100 * float((n["abstract"] == "").mean()), 1)
    out["sample_titles"] = n.sample(12, random_state=1)[["category", "title"]].values.tolist()
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    report = {}
    print("1. Checking the GPU...")
    try:
        report["gpu"] = check_gpu()
        g = report["gpu"]
        print(f"   PyTorch {g['torch']}, " + (f"{g['gpu']} with {g['memory_gb']} GB, about {g['gpu_speedup']}x faster "
                                               f"than the processor" if g["cuda_available"] else "NO GPU found"))
    except Exception as error:
        report["gpu"] = {"error": repr(error)}
        print("   GPU check failed:", error)
    print("2. Downloading MIND small from Hugging Face (a few hundred MB, once)...")
    folders = get("small")
    print("3. Describing the data...")
    report["mind_small"] = describe(folders)
    s = report["mind_small"]
    print(f"   train: {s['train']['impressions']:,} impressions, {s['train']['users']:,} users, "
          f"{s['train']['articles']:,} articles")
    print(f"   dev:   {s['dev']['impressions']:,} impressions, {s['dev']['users']:,} users")
    (RESULTS / "data_check.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nDone. Saved results/data_check.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "data_check_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Tell Claude: the details are in results/data_check_error.txt")
        sys.exit(1)
