# Lumen AI

**A news reader that learns what you like from what you read, keeps room for stories outside your bubble, and
rewrites clickbait headlines plainly.** It rebuilds the core of Artifact, the AI news app made by Instagram's
co-founders (2023 to 2024): a PyTorch recommender trained on 189,519 real clicks, a fine-tuned clickbait spotter that
beats Gemini at the job, and Gemini rewriting flagged headlines from the article itself.

Every story is a star and every topic a planet in a 3D galaxy. Read a few stories and your feed lights up amber across
the galaxy, with threads back to what you read; clickbait headlines flicker red until you rewrite them.

**Live demo:** [saadzahid2k19-boop.github.io/Lumen-AI](https://saadzahid2k19-boop.github.io/Lumen-AI/) (free and
always on: the recommender runs in your browser, so there's no server to sleep, and your reading history never leaves
your device)

![The galaxy: a planet for every topic, your feed in amber](screenshots/galaxy.png)

## Results

| What was tested | Result |
|---|---|
| Recommender on a day of clicks it never saw (MIND small, 15 November, 73,152 impressions) | **AUC 0.647**, MRR 0.300, nDCG@10 0.395. Baselines: random 0.501, most popular 0.532, same topic as history 0.597, headline similarity 0.626 |
| Same model with its headline encoder frozen vs fine-tuned | 0.639 frozen, **0.647** with the top 4 of bge-small's 12 layers learning from clicks (2.3 GB of GPU memory, 15 minutes a round) |
| Exploration (share of a 10-story feed kept for topics the reader doesn't follow) | 0% / 10% / 20% / 30%: clicks caught **52.6 / 51.1 / 49.4 / 47.8%**, stories from new topics 26.7 / 32.9 / 38.9 / 44.8%. Artifact used 10-20% |
| Clickbait spotter (RoBERTa fine-tuned on 15,801 posts rated by five people each), 4,387 posts it never saw | **F1 0.708**, AUC 0.913, accuracy 0.847. Keyword baseline (TF-IDF + logistic regression): F1 0.546. The 2017 challenge winner: F1 0.683 on the official test set |
| Spotter vs Gemini 3.1 Flash-Lite on the same 400 posts | Spotter **F1 0.696**, AUC 0.900; Gemini F1 0.597, AUC 0.801. Spotter: 0.43 ms a headline on a laptop GPU. Gemini: 0.34 s and about $0.012 per 1,000 headlines |
| Gemini rewrites of 580 flagged headlines, re-checked by the spotter | Average clickbait score **0.68 to 0.33**; 17% still read as clickbait. In the 60-post comparison: 80% no longer flagged, and 79.5% of the rewrites' words appear in the article |
| The browser's copy of the recommender (TypeScript) vs PyTorch | Same taste vectors (to within 0.0001) and the **same top 10 stories** for every saved test user |

Honest notes: MIND's published NRMS results on the small set run about AUC 0.54-0.60 in recent papers, so 0.647 is a
solid result, not a record. 88% of the test day's users never appeared in training and 66% of its articles were never
clicked before ("cold start"), which is why the model reads headlines and histories rather than remembering IDs.

## What it does

**A feed that learns.** Open any star and choose *Read this*. Your browser runs the recommender's user encoder over
the stories you've read and scores all 2,000 stories for you. Each pick says which story you read it's most like.

**Room outside your bubble.** The *Explore other topics* slider keeps part of the feed for planets you haven't
visited. Those picks light up cyan, and the camera pulls back to show where they come from.

**Clickbait, flagged and fixed.** Clickbait stories flicker red. *Rewrite headline* swaps in Gemini's plain version,
written only from facts in the article, with the spotter's score before and after.

| | |
|---|---|
| ![Visiting a planet: every ringed star is a story](screenshots/planet.png) | ![A clickbait headline rewritten](screenshots/rewrite.png) |

**A backend and an MCP server.** The same features run as a FastAPI web API (feed, clickbait check, live Gemini
rewrite, search, monitoring) and as an MCP server, so an AI assistant such as Claude Desktop can use Lumen's tools.

## How it works

```
MIND clicks (50,000 users) ──► PyTorch recommender ──► article vectors + user encoder ──► browser (TypeScript)
                                 bge-small headlines,        exported to small files          your taste, your feed
                                 self-attention over clicks
Webis posts (rated) ──► RoBERTa clickbait spotter ──► flags ──► Gemini rewrites from the article ──► re-checked
```

- **Recommender (NRMS-style, PyTorch).** Each headline (with its topic) goes through bge-small-en-v1.5 and a small
  network into 256 numbers. The user encoder puts a learned start vector in front of your last 30 clicks, runs
  8-head self-attention over them and pools them into one taste vector; a story's score is how well the two line
  up. Trained on 9-13 November to pick the clicked story out of five, the round chosen on 14 November, results
  reported on 15 November only.
- **Fine-tuning.** The top 4 of bge-small's layers keep learning from the clicks (bf16, de-duplicated headlines per
  batch, so it fits an 8 GB laptop GPU).
- **Exploration.** Epsilon-greedy, like Artifact: a share of the feed goes to random stories from topics you haven't
  read, spread through the list rather than bunched at the end.
- **Clickbait.** RoBERTa-base predicts the raters' average score (0 to 1), split by article so no story appears in
  both training and test.
- **Rewrites.** Gemini gets the headline and the article and must use only the article's facts, at most 15 words,
  no teasers. Every rewrite is scored again by the spotter.
- **The galaxy.** The 2,000 demo stories are placed by t-SNE on the recommender's own article vectors. Topics are
  planets, placed next to the topics the recommender sees as most alike. Three.js, one draw call for all stories,
  real planet maps, bloom and film-style tone mapping.
- **Why it runs in the browser.** Free hosting that never sleeps: only the user encoder (296,961 numbers, 1.1 MB) and
  the 2,000 article vectors (2 MB) are needed to make a feed, so the site is static and costs nothing.

## Run it

```bash
# 1. Python side (Windows: double-click setup.bat; then each step has its own .bat)
python -m venv .venv && .venv/Scripts/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -r requirements.txt

python check_data.py           # downloads MIND small from Hugging Face, checks the GPU
python train_recommender.py    # baselines + recommender (a few minutes on a GPU)
python train_finetuned.py      # fine-tuned recommender (about 30 minutes)
python check_exploration.py    # the exploration trade-off
python train_clickbait.py      # clickbait spotter
python compare_gemini.py       # spotter vs Gemini (needs a Gemini key in config.json)
python build_demo_data.py      # the files the app uses (frontend/public/data)

# 2. The app
cd frontend && npm install && npm run textures && npm run dev

# 3. The API and the MCP server
python -m uvicorn api:app --port 8000          # docs at http://127.0.0.1:8000/docs
python mcp_server.py                            # MCP over standard input/output

# Tests
python -m pytest && (cd frontend && npm test)
```

**Docker** (the API): `docker build -t lumen-ai .` then `docker run -p 8000:8000 -e GEMINI_API_KEY=... lumen-ai`. Add
`-v "$(pwd)/models/clickbait:/app/models/clickbait"` to switch on the clickbait endpoint (the trained model is 500 MB,
too big for GitHub; `train_clickbait.py` makes it).

**MCP server in Claude Desktop.** Add to `claude_desktop_config.json`:

```json
{ "mcpServers": { "lumen": { "command": "C:/path/to/Lumen-AI/.venv/Scripts/python.exe",
                             "args": ["C:/path/to/Lumen-AI/mcp_server.py"] } } }
```

Tools: `get_feed`, `check_headline`, `rewrite_headline`, `search_articles`, `get_article`.

**Monitoring.** Every API request and Gemini call is logged (answer times, typical and slowest 5%, errors, tokens);
`GET /monitoring` sums them up. Gemini rewrites can be capped per day with `LUMEN_DAILY_LIMIT`.

**Tests.** 28 Python tests (the recommender's numpy copy against saved PyTorch answers, feed rules, exploration share,
API, MCP tools, metrics against scikit-learn) and the app's tests (the TypeScript recommender against PyTorch). GitHub
Actions runs them on every upload, builds the Docker image and publishes the site.

## Data and credits

- **MIND** (Microsoft News Dataset; Wu et al., ACL 2020), MIND small, downloaded from the
  [Recommenders/MIND](https://huggingface.co/datasets/Recommenders/MIND) copy on Hugging Face. Used to train and test
  the recommender only: its licence covers research use, so its headlines are not shown on the site.
- **Webis Clickbait Corpus 2017** (Potthast et al.), [Zenodo record 5530410](https://zenodo.org/records/5530410),
  CC BY 4.0. Trains the clickbait spotter; its test-set posts are the 2,000 stories on the site.
- **Planet maps:** [Solar System Scope](https://www.solarsystemscope.com/textures/), based on NASA imagery, CC BY 4.0.
- **Models:** BAAI/bge-small-en-v1.5 and RoBERTa-base (Hugging Face); Gemini 3.1 Flash-Lite (Google) for rewrites.
- **Inspiration:** Artifact (Nokto, 2023-2024), found through [Loot Drop](https://www.loot-drop.io/startup/1323-artifact).

Code: MIT licence.
