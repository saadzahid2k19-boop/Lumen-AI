import { loadWeights, type Manifest } from "./encoder";
import { Library, type Article } from "./feed";

const base = import.meta.env.BASE_URL + "data/";

async function get(name: string): Promise<Response> {
  const r = await fetch(base + name);
  if (!r.ok) throw new Error(`Couldn't load ${name} (${r.status}).`);
  return r;
}

export async function loadLibrary(): Promise<{ library: Library; source: string }> {
  const [articles, vectors, weights, manifest] = await Promise.all([
    get("articles.json").then((r) => r.json() as Promise<{ dim: number; source: string; articles: Article[] }>),
    get("vectors.bin").then((r) => r.arrayBuffer()),
    get("user_encoder.bin").then((r) => r.arrayBuffer()),
    get("user_encoder.json").then((r) => r.json() as Promise<Manifest>),
  ]);
  return {
    library: new Library(articles.articles, new Float32Array(vectors), articles.dim, loadWeights(weights, manifest)),
    source: articles.source,
  };
}

// The reader's history stays in their own browser only
const KEY = "lumen-read";

export function savedHistory(): number[] {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(v) ? v.filter((x) => Number.isInteger(x)) : [];
  } catch {
    return [];
  }
}

export function saveHistory(read: number[]): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(read));
  } catch {
    /* private window: history just isn't remembered */
  }
}
