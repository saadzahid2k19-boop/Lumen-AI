// The browser's recommender must give the same answers as the PyTorch model it was copied from.
// parity.json holds real users' clicks with PyTorch's taste vector and top 10 stories (saved by build_demo_data.py).
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { loadWeights, userVector, type Manifest } from "./encoder";
import { Library, mulberry32, type Article } from "./feed";

const dir = new URL("../../public/data/", import.meta.url);
const read = (name: string) => readFileSync(new URL(name, dir));
const toBuffer = (b: Buffer) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;

const manifest = JSON.parse(read("user_encoder.json").toString()) as Manifest;
const weights = loadWeights(toBuffer(read("user_encoder.bin")), manifest);
const data = JSON.parse(read("articles.json").toString()) as { dim: number; articles: Article[] };
const vectors = new Float32Array(toBuffer(read("vectors.bin")));
const library = new Library(data.articles, vectors, data.dim, weights);
const cases = JSON.parse(read("parity.json").toString()).cases as { clicks: number[]; user: number[]; top10: number[] }[];

describe("user encoder", () => {
  it("matches PyTorch's taste vectors", () => {
    for (const c of cases) {
      const user = userVector(weights, c.clicks.map((i) => library.vector(i)));
      const worst = Math.max(...c.user.map((v, k) => Math.abs(v - user[k])));
      expect(worst).toBeLessThan(1e-4);
    }
  });

  it("ranks the same top 10 stories", () => {
    for (const c of cases) {
      const user = userVector(weights, c.clicks.map((i) => library.vector(i)));
      const top = data.articles.map((a) => ({ i: a.i, s: library.dot(user, a.i) })).sort((a, b) => b.s - a.s).slice(0, 10);
      expect(top.map((t) => t.i)).toEqual(c.top10);
    }
  });
});

describe("feed", () => {
  const sport = data.articles.filter((a) => a.topic === "sports").slice(0, 5).map((a) => a.i);

  it("has 10 unread stories", () => {
    const feed = library.feed(sport, 0.2);
    expect(feed).toHaveLength(10);
    expect(new Set(feed.map((f) => f.i)).size).toBe(10);
    expect(feed.some((f) => sport.includes(f.i))).toBe(false);
  });

  it("keeps the asked share for other topics", () => {
    expect(library.feed(sport, 0).filter((f) => f.explored)).toHaveLength(0);
    const explored = library.feed(sport, 0.3).filter((f) => f.explored);
    expect(explored).toHaveLength(3);
    expect(explored.every((f) => data.articles[f.i].topic !== "sports")).toBe(true);
  });

  it("works before anything is read", () => {
    expect(library.feed([], 0.2)).toHaveLength(10);
  });

  it("random numbers repeat for the same seed", () => {
    const a = mulberry32(3), b = mulberry32(3);
    expect([a(), a()]).toEqual([b(), b()]);
  });
});
