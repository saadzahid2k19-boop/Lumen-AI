import { useId, useMemo, useState } from "react";
import { group, groupName, tidy, type Library } from "../model/feed";

export function FindStory({ library, onPick }: { library: Library; onPick: (i: number) => void }) {
  const [q, setQ] = useState("");
  const listId = useId();
  const hits = useMemo(() => {
    const words = q.toLowerCase().split(/\s+/).filter((w) => w.length > 1);
    if (!words.length) return [];
    return library.articles
      .filter((a) => {
        const text = `${a.post} ${a.title} ${a.lede}`.toLowerCase();
        return words.every((w) => text.includes(w));
      })
      .slice(0, 8);
  }, [q, library]);

  return (
    <div className="find">
      <input
        type="search"
        placeholder="Find a story"
        aria-label="Find a story"
        aria-controls={listId}
        value={q}
        onChange={(e) => setQ(e.target.value)}
      />
      {q.trim().length > 1 && (
        <ul id={listId} className="find-list">
          {hits.length === 0 && <li className="find-none">No story mentions that. Try a shorter word.</li>}
          {hits.map((a) => (
            <li key={a.i}>
              <button
                onClick={() => {
                  onPick(a.i);
                  setQ("");
                }}
              >
                <span className="feed-topic">{groupName(group(a))}</span>
                {tidy(a.post)}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
