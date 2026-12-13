// The recommender's user encoder, running in the visitor's browser: the same maths as lumen/user_encoder.py
// (checked against PyTorch by encoder.test.ts). It reads the vectors of the stories someone read, oldest first,
// and returns one 256-number "taste" vector. A story's score is taste . story vector.
//
// 1. a learned start vector goes in front of the clicks
// 2. self-attention with 8 heads: every click looks at every other click
// 3. add the input back and normalise (LayerNorm)
// 4. attention pooling: score each position, softmax, weighted average

export interface Manifest {
  heads: number;
  tensors: Record<string, { offset: number; shape: number[] }>;
}

export interface Weights {
  heads: number;
  dim: number;
  hidden: number;
  t: Record<string, Float32Array>;
}

export function loadWeights(buffer: ArrayBuffer, manifest: Manifest): Weights {
  const flat = new Float32Array(buffer);
  const t: Record<string, Float32Array> = {};
  for (const [name, { offset, shape }] of Object.entries(manifest.tensors)) {
    const size = shape.reduce((a, b) => a * b, 1);
    t[name] = flat.subarray(offset, offset + size);
  }
  return { heads: manifest.heads, dim: manifest.tensors.start.shape[0], hidden: manifest.tensors.pool1_b.shape[0], t };
}

// out[r] = W x[r] + b for every row r; W is [outDim, inDim], rows stored one after another
function linear(x: Float32Array, rows: number, inDim: number, w: Float32Array, b: Float32Array, outDim: number): Float32Array {
  const out = new Float32Array(rows * outDim);
  for (let r = 0; r < rows; r++) {
    const xo = r * inDim;
    for (let j = 0; j < outDim; j++) {
      let s = b[j];
      const wo = j * inDim;
      for (let k = 0; k < inDim; k++) s += w[wo + k] * x[xo + k];
      out[r * outDim + j] = s;
    }
  }
  return out;
}

function softmaxInPlace(a: Float32Array | number[]): void {
  let max = -Infinity;
  for (const v of a) max = Math.max(max, v);
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    a[i] = Math.exp(a[i] - max);
    sum += a[i];
  }
  for (let i = 0; i < a.length; i++) a[i] /= sum;
}

export function userVector(w: Weights, clicks: Float32Array[]): Float32Array {
  const { dim: d, heads, hidden, t } = w;
  const n = clicks.length + 1;
  const x = new Float32Array(n * d);
  x.set(t.start, 0);
  clicks.forEach((c, i) => x.set(c, (i + 1) * d));

  // self-attention
  const qkv = linear(x, n, d, t.in_w, t.in_b, 3 * d);
  const hd = d / heads;
  const scale = 1 / Math.sqrt(hd);
  const mixed = new Float32Array(n * d);
  const att = new Float32Array(n);
  for (let h = 0; h < heads; h++) {
    const off = h * hd;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        let s = 0;
        for (let k = 0; k < hd; k++) s += qkv[i * 3 * d + off + k] * qkv[j * 3 * d + d + off + k];
        att[j] = s * scale;
      }
      softmaxInPlace(att);
      for (let k = 0; k < hd; k++) {
        let s = 0;
        for (let j = 0; j < n; j++) s += att[j] * qkv[j * 3 * d + 2 * d + off + k];
        mixed[i * d + off + k] = s;
      }
    }
  }
  const attended = linear(mixed, n, d, t.out_w, t.out_b, d);

  // add back + LayerNorm
  const y = new Float32Array(n * d);
  for (let i = 0; i < n; i++) {
    let mean = 0;
    for (let k = 0; k < d; k++) mean += x[i * d + k] + attended[i * d + k];
    mean /= d;
    let v = 0;
    for (let k = 0; k < d; k++) v += (x[i * d + k] + attended[i * d + k] - mean) ** 2;
    const inv = 1 / Math.sqrt(v / d + 1e-5);
    for (let k = 0; k < d; k++) y[i * d + k] = (x[i * d + k] + attended[i * d + k] - mean) * inv * t.ln_w[k] + t.ln_b[k];
  }

  // attention pooling
  const hid = linear(y, n, d, t.pool1_w, t.pool1_b, hidden);
  const weights = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = t.pool2_b[0];
    for (let k = 0; k < hidden; k++) s += Math.tanh(hid[i * hidden + k]) * t.pool2_w[k];
    weights[i] = s;
  }
  softmaxInPlace(weights);
  const out = new Float32Array(d);
  for (let i = 0; i < n; i++) for (let k = 0; k < d; k++) out[k] += weights[i] * y[i * d + k];
  return out;
}
