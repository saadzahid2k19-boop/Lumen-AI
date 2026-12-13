import { useEffect, useRef } from "react";

// Results measured on the laptop (results/*.json). AUC: how often a clicked story is ranked above a skipped one.
const ranking = [
  { name: "Random order", auc: 0.501 },
  { name: "Most popular", auc: 0.532 },
  { name: "Same topic as what you read", auc: 0.597 },
  { name: "Headline similarity", auc: 0.626 },
  { name: "Lumen, headline model frozen", auc: 0.639 },
  { name: "Lumen, headline model fine-tuned", auc: 0.647, ours: true },
];

const exploration = [
  { share: "0%", caught: 52.6, newTopics: 26.7 },
  { share: "10%", caught: 51.1, newTopics: 32.9 },
  { share: "20%", caught: 49.4, newTopics: 38.9 },
  { share: "30%", caught: 47.8, newTopics: 44.8 },
];

export function HowItWorks({ onClose }: { onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => box.current?.focus(), []);
  const lo = 0.5, hi = 0.66;

  return (
    <div className="drawer-back" onClick={onClose}>
      <div className="drawer" role="dialog" aria-modal="true" aria-labelledby="how-title" tabIndex={-1} ref={box} onClick={(e) => e.stopPropagation()}>
        <button className="close" onClick={onClose} aria-label="Close">
          ×
        </button>
        <h1 id="how-title">How Lumen works</h1>
        <p className="lead">
          Lumen rebuilds Artifact, the news app made by Instagram's co-founders (2023 to 2024): a feed that learns from what
          you read, keeps some room for topics you don't, and rewrites clickbait headlines.
        </p>

        <h2>The feed learns from your reading</h2>
        <p>
          A recommender written in PyTorch learned from 189,519 clicks by 50,000 people on MSN News (Microsoft's MIND
          dataset). It turns every headline into 256 numbers, then reads the last 30 stories you opened and works out
          your taste. That part, about 300,000 numbers, runs here in your browser, so your reading history never leaves this device.
        </p>
        <p>Tested on a later day of clicks it had never seen (73,152 times someone was shown a list of stories):</p>
        <figure className="bars" aria-label="Ranking quality, AUC">
          {ranking.map((r) => (
            <div className={`bar-row ${r.ours ? "ours" : ""}`} key={r.name}>
              <span className="bar-name">{r.name}</span>
              <span className="bar-track">
                <span className="bar-fill" style={{ width: `${((r.auc - lo) / (hi - lo)) * 100}%` }} />
              </span>
              <span className="bar-value">{r.auc.toFixed(3)}</span>
            </div>
          ))}
          <figcaption>
            AUC: how often a story someone clicked is ranked above one they skipped. 0.5 is a coin toss. The bars start
            at 0.5.
          </figcaption>
        </figure>

        <h2>Exploring costs a little and widens a lot</h2>
        <p>
          The slider keeps part of the feed for topics you haven't read. On the test day, with a feed of 10 stories:
        </p>
        <table>
          <thead>
            <tr>
              <th scope="col">Explore</th>
              <th scope="col">Clicks the feed caught</th>
              <th scope="col">Stories from new topics</th>
            </tr>
          </thead>
          <tbody>
            {exploration.map((e) => (
              <tr key={e.share}>
                <td>{e.share}</td>
                <td>{e.caught}%</td>
                <td>{e.newTopics}%</td>
              </tr>
            ))}
          </tbody>
        </table>

        <h2>Clickbait flickers, rewrites steady it</h2>
        <p>
          A RoBERTa model fine-tuned on 15,801 news posts rated by five people each spots clickbait. On 400 posts
          it never saw, it scored F1 0.696; Gemini 3.1 Flash-Lite, asked to rate the same posts, scored 0.597. It takes 0.43
          milliseconds a headline on a laptop GPU. Flagged headlines are rewritten by Gemini using only facts from the article, then checked again:
          the average clickbait score fell from 0.68 to 0.33, and 17% of rewrites still read as clickbait.
        </p>

        <h2>The galaxy</h2>
        <p>
          Every star is a story and every planet a topic. Topics the recommender sees as related sit next to each other
          along the spiral arms, and around each planet, stories it sees as alike sit close together (placed with
          t-SNE). The 2,000 stories are posts by US news publishers from the Webis Clickbait Corpus 2017 (Potthast et
          al., CC BY 4.0), each given a MIND topic from its nearest MIND headlines (right 77% of the time). MIND's own
          headlines aren't shown here: its licence covers research use only.
        </p>
        <p className="small-print">
          Stories are the stars inside a thin ring; the plain dots behind them are just the galaxy. Amber: your feed.
          Cyan: picked to widen it. White: stories you've read. Red and flickering: clickbait. Planet surfaces: Solar
          System Scope, made from NASA images (CC BY 4.0).
        </p>
      </div>
    </div>
  );
}
