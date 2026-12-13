import { useState } from "react";
import { group, groupName, tidy, type FeedItem, type Library } from "../model/feed";

interface Props {
  library: Library;
  feed: FeedItem[];
  read: number[];
  steady: number[];
  selected: number | null;
  explore: number;
  onExplore: (v: number) => void;
  onPick: (i: number) => void;
  onClear: () => void;
  onZoom: (factor: number) => void;
}

export function FeedList({ library, feed, read, steady, selected, explore, onExplore, onPick, onClear, onZoom }: Props) {
  const [open, setOpen] = useState(true);
  return (
    <section className={`feed ${open ? "open" : "shut"}`} aria-label="Your feed">
      <div className="feed-head">
        <h2>Your feed</h2>
        <button className="quiet small" onClick={() => setOpen(!open)} aria-expanded={open}>
          {open ? "Hide" : "Show"}
        </button>
      </div>
      <p className="feed-sub">
        {read.length === 0
          ? "A first guess. Open any star and choose Read this, and the feed learns from it."
          : `Learned from the ${read.length === 1 ? "story" : `${Math.min(read.length, 30)} stories`} you read.`}
      </p>

      <ol className="feed-list">
        {feed.map((f) => {
          const a = library.articles[f.i];
          const bait = a.clickbait >= 0.5 && !steady.includes(f.i);
          return (
            <li key={f.i}>
              <button className={`feed-item ${f.explored ? "explored" : ""} ${selected === f.i ? "current" : ""}`} onClick={() => onPick(f.i)}>
                <span className="feed-topic">
                  {groupName(group(a))}
                  {f.explored && <span className="tag">new topic</span>}
                  {bait && <span className="tag bait">clickbait</span>}
                </span>
                <span className="feed-headline">{steady.includes(f.i) && a.rewrite ? a.rewrite : tidy(a.post)}</span>
              </button>
            </li>
          );
        })}
      </ol>

      <div className="explore">
        <label htmlFor="explore">
          Explore other topics <strong>{Math.round(explore * 100)}%</strong>
        </label>
        <input
          id="explore"
          type="range"
          min={0}
          max={0.5}
          step={0.1}
          value={explore}
          onChange={(e) => onExplore(Number(e.target.value))}
        />
        <p className="feed-sub">Artifact kept 10 to 20% of its feed for topics you don't usually read.</p>
      </div>

      <div className="feed-foot">
        <span className="zoom">
          <button className="quiet small" onClick={() => onZoom(0.7)} aria-label="Zoom in">
            +
          </button>
          <button className="quiet small" onClick={() => onZoom(1.4)} aria-label="Zoom out">
            −
          </button>
        </span>
        {read.length > 0 && (
          <button className="quiet small" onClick={onClear}>
            Clear reading history
          </button>
        )}
      </div>
    </section>
  );
}
