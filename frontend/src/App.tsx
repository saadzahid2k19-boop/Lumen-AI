import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Galaxy, type Planet } from "./galaxy/Galaxy";
import { lookFor } from "./galaxy/planets";
import { loadLibrary, saveHistory, savedHistory } from "./model/data";
import { group, groupName, tidy, type Library } from "./model/feed";
import { StoryPanel } from "./components/StoryPanel";
import { FeedList } from "./components/FeedList";
import { HowItWorks } from "./components/HowItWorks";
import { FindStory } from "./components/FindStory";

export default function App() {
  const [library, setLibrary] = useState<Library | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [read, setRead] = useState<number[]>(savedHistory);
  const [explore, setExplore] = useState(0.2);
  const [selected, setSelected] = useState<number | null>(null);
  const [steady, setSteady] = useState<number[]>([]); // stories whose headline the reader has rewritten
  const [hover, setHover] = useState<{ i: number; x: number; y: number } | null>(null);
  const [hoverPlanet, setHoverPlanet] = useState<{ p: Planet; x: number; y: number } | null>(null);
  const [planet, setPlanet] = useState<Planet | null>(null); // the planet being visited
  const [planetOf, setPlanetOf] = useState<Int32Array | null>(null);
  const [howOpen, setHowOpen] = useState(false);
  const host = useRef<HTMLDivElement>(null);
  const labelLayer = useRef<HTMLDivElement>(null);
  const galaxy = useRef<Galaxy | null>(null);

  useEffect(() => {
    loadLibrary()
      .then(({ library }) => setLibrary(library))
      .catch((e: Error) => setProblem(e.message));
  }, []);

  const feed = useMemo(() => (library ? library.feed(read, explore, 10, 7 + read.length) : []), [library, read, explore]);

  const select = useCallback((i: number | null) => {
    setSelected(i);
    galaxy.current?.focusStory(i);
  }, []);

  const visit = useCallback((p: Planet | null) => {
    setPlanet(p);
    galaxy.current?.focusPlanet(p ? p.index : null);
  }, []);

  // build the galaxy once the data is in
  useEffect(() => {
    if (!library || !host.current || !labelLayer.current) return;
    const g = new Galaxy(host.current, labelLayer.current, library.articles, library.vectors, library.dim, {
      hoverStory: (i, x, y) => setHover(i === null ? null : { i, x, y }),
      hoverPlanet: (p, x, y) => setHoverPlanet(p === null ? null : { p, x, y }),
      selectStory: (i) => select(i),
      selectPlanet: (p) => visit(p),
    });
    galaxy.current = g;
    setPlanetOf(g.layout.planetOf);
    return () => {
      g.dispose();
      galaxy.current = null;
    };
  }, [library, select, visit]);

  // light the stars: feed amber, exploration cyan, read white; threads from what you read
  useEffect(() => {
    const g = galaxy.current;
    if (!g) return;
    g.setStates(feed.filter((f) => !f.explored).map((f) => f.i), feed.filter((f) => f.explored).map((f) => f.i), read);
    g.setLinks(feed.filter((f) => f.because !== null).map((f) => [f.because!, f.i] as [number, number]));
  }, [feed, read, planetOf]);

  useEffect(() => galaxy.current?.setSteady(steady), [steady, planetOf]);
  useEffect(() => saveHistory(read), [read]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (howOpen) setHowOpen(false);
      else if (selected !== null) select(null);
      else if (planet) visit(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [howOpen, selected, planet, select, visit]);

  const changeExplore = (v: number) => {
    setExplore(v);
    galaxy.current?.pullBack(v);
  };

  if (problem) {
    return (
      <main className="message">
        <h1>Lumen</h1>
        <p>The galaxy didn't load: {problem}</p>
        <p>Refresh the page to try again.</p>
      </main>
    );
  }

  const story = library && selected !== null ? library.articles[selected] : null;
  const inFeed = feed.find((f) => f.i === selected);
  const planetFeed = planet && planetOf ? feed.filter((f) => planetOf[f.i] === planet.index).length : 0;

  return (
    <div className={`app ${library ? "ready" : "loading"} ${story ? "has-story" : ""}`}>
      <div className="chart" ref={host} aria-label="A galaxy of 2,000 news stories, with a planet for each topic. Use the feed list or Find a story to choose a story." />
      <div className="labels" aria-hidden="true" ref={labelLayer} />

      {hover && library && hover.i !== selected && (
        <div className="tooltip" style={{ left: hover.x, top: hover.y }} aria-hidden="true">
          <span className="tooltip-topic">{groupName(group(library.articles[hover.i]))}</span>
          {steady.includes(hover.i) && library.articles[hover.i].rewrite ? library.articles[hover.i].rewrite : tidy(library.articles[hover.i].post)}
        </div>
      )}
      {hoverPlanet && !hover && hoverPlanet.p.index !== planet?.index && (
        <div className="tooltip" style={{ left: hoverPlanet.x, top: hoverPlanet.y }} aria-hidden="true">
          <strong>{hoverPlanet.p.name}</strong>
          <span className="tooltip-topic">{hoverPlanet.p.count} stories. Click to fly there.</span>
        </div>
      )}

      <header className="bar">
        <div className="wordmark">
          <span className="mark" aria-hidden="true" />
          Lumen
        </div>
        {library && <FindStory library={library} onPick={select} />}
        <button className="quiet" onClick={() => setHowOpen(true)}>
          How it works
        </button>
      </header>

      {!library && <p className="developing">Forming the galaxy…</p>}

      {planet && (
        <div className="visiting" role="status">
          <span className="swatch" aria-hidden="true" style={{ background: lookFor(planet.g).colors[0] }} />
          <span className="visiting-text">
            <strong>{planet.name}</strong>
            <span className="visiting-sub">
              {planet.count} stories{planetFeed ? `, ${planetFeed} in your feed` : ""}. Each ringed star is one: click to read it.
            </span>
          </span>
          <button className="quiet small" onClick={() => visit(null)}>
            Back to the galaxy
          </button>
        </div>
      )}

      {library && story && (
        <StoryPanel
          key={story.i}
          library={library}
          story={story}
          item={inFeed}
          isRead={read.includes(story.i)}
          rewritten={steady.includes(story.i)}
          onRead={() => setRead((r) => (r.includes(story.i) ? r : [...r, story.i]))}
          onRewrite={() => setSteady((s) => (s.includes(story.i) ? s : [...s, story.i]))}
          onPick={select}
          onClose={() => select(null)}
        />
      )}

      {library && (
        <FeedList
          library={library}
          feed={feed}
          read={read}
          steady={steady}
          selected={selected}
          explore={explore}
          onExplore={changeExplore}
          onPick={select}
          onClear={() => {
            setRead([]);
            select(null);
          }}
          onZoom={(f) => galaxy.current?.zoom(f)}
        />
      )}

      {howOpen && <HowItWorks onClose={() => setHowOpen(false)} />}
    </div>
  );
}
