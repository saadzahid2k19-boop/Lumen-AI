import { useEffect, useRef, useState } from "react";
import { group, groupName, tidy, type Article, type FeedItem, type Library } from "../model/feed";

interface Props {
  library: Library;
  story: Article;
  item?: FeedItem;
  isRead: boolean;
  rewritten: boolean;
  onRead: () => void;
  onRewrite: () => void;
  onPick: (i: number) => void;
  onClose: () => void;
}

export function Score({ value }: { value: number }) {
  const bait = value >= 0.5;
  return (
    <span className={`score ${bait ? "bait" : "plain"}`}>
      <span className="score-track" aria-hidden="true">
        <span className="score-fill" style={{ width: `${Math.round(value * 100)}%` }} />
      </span>
      {value.toFixed(2)}
    </span>
  );
}

export function StoryPanel({ library, story, item, isRead, rewritten, onRead, onRewrite, onPick, onClose }: Props) {
  const heading = useRef<HTMLHeadingElement>(null);
  const [turning, setTurning] = useState(false);
  const bait = story.clickbait >= 0.5;
  const showRewrite = rewritten && !!story.rewrite;

  useEffect(() => heading.current?.focus(), []);

  const rewrite = () => {
    setTurning(true);
    window.setTimeout(() => {
      onRewrite();
      setTurning(false);
    }, 420);
  };

  return (
    <aside className="panel" aria-label="Story">
      <button className="close" onClick={onClose} aria-label="Close story">
        ×
      </button>
      <p className="panel-topic">{groupName(group(story))}</p>

      <h1 ref={heading} tabIndex={-1} className={`headline ${bait && !showRewrite ? "buzzing" : ""} ${turning ? "turning" : ""}`}>
        {showRewrite ? story.rewrite : tidy(story.post)}
      </h1>

      {bait ? (
        <div className="bait-box">
          {showRewrite ? (
            <>
              <p className="was">
                Was: <s>{tidy(story.post)}</s>
              </p>
              <p className="meter-line">
                Clickbait <Score value={story.clickbait} /> before, <Score value={story.rewrite_clickbait ?? 0} /> after
              </p>
              <p className="note">
                {(story.rewrite_clickbait ?? 0) >= 0.5
                  ? "Rewritten by Gemini from the article, but the spotter still reads it as clickbait."
                  : "Rewritten by Gemini using only facts from the article, then re-checked by the spotter."}
              </p>
            </>
          ) : (
            <>
              <p className="meter-line">
                Clickbait <Score value={story.clickbait} />
              </p>
              <p className="note">This headline teases instead of telling. The spotter flags anything above 0.50.</p>
              {story.rewrite && (
                <button className="action bait-action" onClick={rewrite}>
                  Rewrite headline
                </button>
              )}
            </>
          )}
        </div>
      ) : (
        <p className="meter-line">
          Clickbait <Score value={story.clickbait} />
        </p>
      )}

      <div className="article">
        <h2>{story.title}</h2>
        <p>{story.lede}</p>
      </div>

      {item && (
        <p className="why">
          {item.explored
            ? "In your feed to widen it: a topic you haven't read yet."
            : item.because !== null
              ? (
                  <>
                    In your feed because you read{" "}
                    <button className="link" onClick={() => onPick(item.because!)}>
                      {tidy(library.articles[item.because].post)}
                    </button>
                  </>
                )
              : "In your feed as a first guess. Read a story to make it yours."}
        </p>
      )}

      <button className="action" onClick={onRead} disabled={isRead}>
        {isRead ? "In your reading history" : "Read this"}
      </button>
    </aside>
  );
}
