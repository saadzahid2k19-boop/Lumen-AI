// The feed: score every unread story against the reader's taste, keep the best, and (like Artifact) give a share
// of the slots to topics they don't usually read. Same rules as lumen/explore.py and lumen/service.py.
import { userVector, type Weights } from "./encoder";

export interface Article {
  i: number;
  post: string;
  title: string;
  lede: string;
  topic: string;
  subtopic: string;
  clickbait: number;
  raters: number;
  pos: [number, number, number];
  rewrite?: string;
  rewrite_clickbait?: number;
}

export interface FeedItem {
  i: number;
  score: number;
  explored: boolean;
  because: number | null; // the read story this one is most like
}

export const HISTORY = 30;

export class Library {
  constructor(
    public articles: Article[],
    public vectors: Float32Array, // articles.length x dim
    public dim: number,
    public weights: Weights,
  ) {}

  vector(i: number): Float32Array {
    return this.vectors.subarray(i * this.dim, (i + 1) * this.dim);
  }

  dot(a: Float32Array, i: number): number {
    const o = i * this.dim;
    let s = 0;
    for (let k = 0; k < this.dim; k++) s += a[k] * this.vectors[o + k];
    return s;
  }

  feed(read: number[], explore: number, size = 10, seed = 7): FeedItem[] {
    const clicks = read.slice(-HISTORY);
    const taste = userVector(this.weights, clicks.map((c) => this.vector(c)));
    const readSet = new Set(read);
    const readTopics = new Set(clicks.map((c) => this.articles[c].topic));
    const order = this.articles
      .filter((a) => !readSet.has(a.i))
      .map((a) => ({ i: a.i, score: this.dot(taste, a.i) }))
      .sort((a, b) => b.score - a.score);

    const nExplore = Math.round(explore * size);
    let exploit = order.slice(0, size - nExplore);
    const rest = order.slice(size - nExplore);
    let outside = rest.filter((o) => !readTopics.has(this.articles[o.i].topic));
    if (outside.length === 0) outside = rest;
    const rng = mulberry32(seed);
    const explored: typeof order = [];
    const pool = [...outside];
    while (explored.length < nExplore && pool.length) explored.push(pool.splice(Math.floor(rng() * pool.length), 1)[0]);
    if (explored.length < nExplore) {
      const taken = new Set(explored.map((e) => e.i));
      exploit = exploit.concat(rest.filter((r) => !taken.has(r.i)).slice(0, nExplore - explored.length));
    }

    const items: FeedItem[] = exploit.map((o) => ({ i: o.i, score: o.score, explored: false, because: this.closest(clicks, o.i) }));
    explored.forEach((o, k) => {
      const slot = Math.min(items.length, Math.round(((k + 1) * size) / (nExplore + 1)));
      items.splice(slot, 0, { i: o.i, score: o.score, explored: true, because: null });
    });
    return items.slice(0, size);
  }

  closest(clicks: number[], i: number): number | null {
    let best: number | null = null;
    let bestScore = -Infinity;
    const v = this.vector(i);
    for (const c of clicks) {
      const s = this.dot(v, c);
      if (s > bestScore) [best, bestScore] = [c, s];
    }
    return best;
  }
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Readable names for MIND's topics; big "news" is split by its subtopics so the chart has real constellations
const NAMES: Record<string, string> = {
  autos: "Cars", entertainment: "Entertainment", finance: "Money", foodanddrink: "Food and drink", health: "Health",
  lifestyle: "Lifestyle", movies: "Film", music: "Music", sports: "Sport", travel: "Travel", tv: "TV",
  video: "Video", weather: "Weather", newspolitics: "Politics", newsus: "US news", newsworld: "World",
  newsscienceandtechnology: "Science and tech", newscrime: "Crime", newsopinion: "Opinion", news: "News",
};

export function group(a: Article): string {
  return a.topic === "news" && NAMES[a.subtopic] ? a.subtopic : a.topic;
}

export function groupName(g: string): string {
  return NAMES[g] ?? g.charAt(0).toUpperCase() + g.slice(1);
}

// Tweets carry retweet tags, links and line breaks: tidy them for reading
export function tidy(post: string): string {
  return post
    .replace(/^RT @\w+:\s*/i, "")
    .replace(/https?:\/\/\S+/g, "")
    .replace(/\s+/g, " ")
    .trim();
}
