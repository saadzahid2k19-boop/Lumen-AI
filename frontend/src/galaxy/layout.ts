// Where everything sits in the galaxy.
// Each topic is a planet on one of two spiral arms. Topics the recommender sees as related (their stories' average
// vectors point the same way) are placed next to each other along the arms. Each story is a star in a swarm around
// its planet, arranged by the t-SNE map so similar stories stay close together.
import { group, groupName, type Article } from "../model/feed";

export interface Planet {
  g: string;
  name: string;
  count: number;
  radius: number;
  center: [number, number, number];
  color: [number, number, number];
  index: number;
}

export interface Layout {
  planets: Planet[];
  stars: Float32Array; // xyz for every story
  planetOf: Int32Array; // which planet each story belongs to
}

export const ARM_TURNS = 0.85; // how far each arm winds round (in full turns)
export const INNER = 54;
export const OUTER = 200;

export function armPoint(t: number, arm: number): [number, number] {
  const angle = t * ARM_TURNS * Math.PI * 2 + arm * Math.PI;
  const r = INNER + (OUTER - INNER) * t;
  return [r * Math.cos(angle), r * Math.sin(angle)];
}

// muted, clearly different colours: hues spread round the colour wheel by the golden angle
function colour(k: number): [number, number, number] {
  const h = (k * 137.508 + 20) % 360;
  const s = 0.42, l = 0.58;
  const f = (n: number) => {
    const kk = (n + h / 30) % 12;
    return l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(kk - 3, 9 - kk, 1));
  };
  return [f(0), f(8), f(4)];
}

export function computeLayout(articles: Article[], vectors: Float32Array, dim: number): Layout {
  const members = new Map<string, number[]>();
  for (const a of articles) {
    const g = group(a);
    if (!members.has(g)) members.set(g, []);
    members.get(g)!.push(a.i);
  }

  // average direction of each topic's stories
  const keys = [...members.keys()];
  const mean = new Map<string, Float32Array>();
  for (const g of keys) {
    const m = new Float32Array(dim);
    for (const i of members.get(g)!) for (let k = 0; k < dim; k++) m[k] += vectors[i * dim + k];
    const norm = Math.hypot(...m) || 1;
    mean.set(g, m.map((v) => v / norm));
  }
  const sim = (a: string, b: string) => {
    const x = mean.get(a)!, y = mean.get(b)!;
    let s = 0;
    for (let k = 0; k < dim; k++) s += x[k] * y[k];
    return s;
  };

  // a chain that always steps to the most similar topic not yet placed, starting from the biggest
  const left = new Set(keys);
  const chain = [keys.reduce((a, b) => (members.get(a)!.length >= members.get(b)!.length ? a : b))];
  left.delete(chain[0]);
  while (left.size) {
    const last = chain[chain.length - 1];
    let best = "", bestSim = -Infinity;
    for (const g of left) if (sim(last, g) > bestSim) [best, bestSim] = [g, sim(last, g)];
    chain.push(best);
    left.delete(best);
  }

  // first half of the chain runs out along arm 0, the second half back in along arm 1
  const half = Math.ceil(chain.length / 2);
  const planets: Planet[] = chain.map((g, k) => {
    const arm = k < half ? 0 : 1;
    const n = arm === 0 ? half : chain.length - half;
    const pos = arm === 0 ? k : chain.length - 1 - k;
    const t = (pos + 0.6) / (n + 0.2);
    const [x, z] = armPoint(t, arm);
    const count = members.get(g)!.length;
    return { g, name: groupName(g), count, radius: 2 + Math.sqrt(count) * 0.42, center: [x, ((k * 7) % 5) - 2, z], color: colour(k), index: k };
  });

  // each story: its place in the t-SNE map relative to its topic's middle, squeezed into a swarm round the planet
  const stars = new Float32Array(articles.length * 3);
  const planetOf = new Int32Array(articles.length);
  for (const p of planets) {
    const ids = members.get(p.g)!;
    const c = [0, 1, 2].map((d) => ids.reduce((s, i) => s + articles[i].pos[d], 0) / ids.length);
    const spread = Math.max(...ids.map((i) => Math.hypot(...[0, 1, 2].map((d) => articles[i].pos[d] - c[d])))) || 1;
    const reach = p.radius * 1.4 + 6;
    for (const i of ids) {
      let off = [0, 1, 2].map((d) => ((articles[i].pos[d] - c[d]) / spread) * reach);
      off[1] *= 0.55; // a flattened swarm, like a ring system
      const len = Math.hypot(...off);
      const inner = p.radius * 1.35;
      if (len < inner) {
        // nothing sits inside the planet: push it out to just above the surface
        const dir = len > 1e-6 ? off.map((v) => v / len) : [1, 0, 0];
        off = dir.map((v) => v * (inner + (len / inner) * 2));
      }
      planetOf[i] = p.index;
      stars.set([p.center[0] + off[0], p.center[1] + off[1], p.center[2] + off[2]], i * 3);
    }
  }
  return { planets, stars, planetOf };
}
