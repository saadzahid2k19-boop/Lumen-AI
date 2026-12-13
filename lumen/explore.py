"""Artifact's exploration: keeping 10-20% of the feed for stories outside a person's usual topics.

A feed that only shows what you already like gets narrow (a "filter bubble"). Artifact's answer (an
"epsilon-greedy" rule) was to fill most of the feed with the model's top picks and a share of it (epsilon) with
stories from topics you don't usually read. This measures what that costs and what it buys, on a feed of 10.
"""
import numpy as np

from lumen.metrics import impression_scores

FEED = 10


def build_feed(scores, cats, user_cats, epsilon, rng, size=FEED):
    """Positions (into the candidate list) of a feed of `size` stories (10 by default). Explored stories go at
    evenly spread slots."""
    FEED = size  # noqa: N806  (same name as the default, so the rest reads the same)
    order = list(np.argsort(-scores, kind="stable"))
    n_explore = int(round(epsilon * FEED))
    exploit = order[:FEED - n_explore]
    rest = order[FEED - n_explore:]
    outside = [i for i in rest if cats[i] not in user_cats] or rest
    explore = list(rng.choice(outside, size=min(n_explore, len(outside)), replace=False)) if n_explore else []
    if len(explore) < n_explore:  # not enough outside stories: fill up with the next-best picks
        spare = [i for i in rest if i not in set(explore)]
        exploit = exploit + spare[:n_explore - len(explore)]
    feed = list(exploit)
    for k, item in enumerate(explore):
        slot = min(len(feed), round((k + 1) * FEED / (n_explore + 1)))
        feed.insert(slot, item)
    return feed[:FEED], set(explore)


def measure(all_scores, all_cands, all_labels, histories, news_category, epsilons=(0.0, 0.1, 0.2, 0.3), seed=0):
    out = {}
    for eps in epsilons:
        rng = np.random.default_rng(seed)
        rows = {"clicks_caught": [], "ndcg@10": [], "topics_in_feed": [], "new_topic_share": [], "explored_click_rate": []}
        explored_shown = explored_clicked = 0
        for scores, cands, labels, hist in zip(all_scores, all_cands, all_labels, histories):
            if len(cands) < FEED + 2 or labels.sum() == 0:
                continue
            cats = news_category[cands]
            user_cats = set(news_category[hist[hist > 0]])
            feed, explored = build_feed(scores, cats, user_cats, eps, rng)
            shown = labels[feed]
            rows["clicks_caught"].append(shown.sum() / labels.sum())
            # nDCG@10 of this feed: score its stories by their place in the feed, everything else below
            ranking = np.zeros(len(cands))
            ranking[feed] = np.arange(len(feed), 0, -1) + 1000
            rows["ndcg@10"].append(impression_scores(labels, ranking)["ndcg@10"] if labels.sum() < len(labels) else 1.0)
            rows["topics_in_feed"].append(len(set(cats[feed])))
            rows["new_topic_share"].append(np.mean([cats[i] not in user_cats for i in feed]))
            explored_shown += len(explored)
            explored_clicked += int(sum(labels[i] for i in explored))
        result = {k: round(float(np.mean(v)), 4) for k, v in rows.items() if k != "explored_click_rate"}
        result["explored_click_rate_percent"] = round(100 * explored_clicked / explored_shown, 2) if explored_shown else None
        result["impressions"] = len(rows["clicks_caught"])
        out[f"{int(eps * 100)}% exploration"] = result
    return out
