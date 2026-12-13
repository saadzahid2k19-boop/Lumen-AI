// The Milky Way behind the planets, built in layers like the real thing:
//   1. a soft glow of unresolved starlight following the spiral arms, brightest at the core
//   2. dark dust lanes along the inner edge of each arm, dimming the glow behind them
//   3. resolved stars: old yellowish ones in the bulge, young blue-white ones in the arms
//   4. pink clouds of glowing hydrogen where new stars are forming, strung along the arms
import * as THREE from "three";
import { ARM_TURNS, INNER, OUTER } from "./layout";

function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(r() + 1e-9)) * Math.cos(2 * Math.PI * r());

function armAngle(t: number, arm: number): number {
  return t * ARM_TURNS * Math.PI * 2 + arm * Math.PI;
}

const glowFragment = /* glsl */ `
  uniform float uDevelop;
  uniform float uInner;
  uniform float uOuter;
  uniform float uTurns;
  varying vec2 vXZ;
  float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
  float noise(vec2 p) {
    vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
  }
  float fbm(vec2 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 5; i++) { s += a * noise(p); p *= 2.1; a *= 0.5; } return s; }
  void main() {
    float r = length(vXZ);
    float theta = atan(vXZ.y, vXZ.x);
    float t = (r - uInner) / (uOuter - uInner);
    float arms = 0.0;
    for (int k = 0; k < 2; k++) {
      float expected = t * uTurns * 6.2831853 + float(k) * 3.1415926;
      float d = mod(theta - expected + 3.1415926, 6.2831853) - 3.1415926;
      arms += exp(-d * d / (0.16 + 0.1 * clamp(t, 0.0, 1.0)));
    }
    float clumps = 0.55 + 0.9 * fbm(vXZ * 0.045);
    float disk = exp(-r / 70.0);
    float bulge = exp(-pow(r / 11.0, 1.3));
    vec3 armLight = vec3(0.42, 0.5, 0.75) * arms * disk * clumps * 0.55;
    vec3 coreLight = vec3(1.0, 0.78, 0.5) * bulge * 1.0 + vec3(0.9, 0.7, 0.45) * exp(-r / 30.0) * 0.14;
    vec3 c = (armLight + coreLight) * (1.0 - smoothstep(OUTER_FADE * 0.55, OUTER_FADE, r));
    gl_FragColor = vec4(c * uDevelop, 1.0);
  }
`;

export function milkyWay(develop: number): { group: THREE.Group; materials: THREE.ShaderMaterial[] } {
  const group = new THREE.Group();
  const materials: THREE.ShaderMaterial[] = [];

  // 1. the glow: a flat disc in the galaxy's plane
  const glow = new THREE.ShaderMaterial({
    vertexShader: /* glsl */ `
      varying vec2 vXZ;
      void main() { vXZ = vec2(position.x, -position.y); // the disc is turned flat, so its y becomes the galaxy's -z
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
    `,
    fragmentShader: glowFragment.replaceAll("OUTER_FADE", (OUTER * 1.35).toFixed(1)),
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
    uniforms: { uDevelop: { value: develop }, uInner: { value: INNER }, uOuter: { value: OUTER }, uTurns: { value: ARM_TURNS } },
  });
  materials.push(glow);
  const disc = new THREE.Mesh(new THREE.PlaneGeometry(OUTER * 2.8, OUTER * 2.8, 1, 1), glow);
  disc.rotation.x = -Math.PI / 2;
  disc.renderOrder = 0;
  group.add(disc);

  const pointsMaterial = (blending: THREE.Blending, maxPx: number) =>
    new THREE.ShaderMaterial({
      vertexShader: /* glsl */ `
        attribute float aSize;
        attribute vec4 aColor;
        attribute float aSeed;
        uniform float uDevelop;
        uniform float uPixelRatio;
        uniform float uMaxPx;
        varying vec4 vColor;
        void main() {
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_Position = projectionMatrix * mv;
          vColor = aColor;
          vColor.a *= smoothstep(aSeed, aSeed + 0.25, uDevelop * 1.25);
          gl_PointSize = clamp(aSize * (300.0 / -mv.z), 0.7, uMaxPx) * uPixelRatio; // stars stay pinpoints up close
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec4 vColor;
        void main() {
          float d = length(gl_PointCoord - 0.5);
          if (d > 0.5) discard;
          float a = exp(-d * d * 18.0);
          gl_FragColor = vec4(vColor.rgb, vColor.a * a);
        }
      `,
      transparent: true, depthWrite: false, blending,
      uniforms: { uDevelop: { value: develop }, uPixelRatio: { value: Math.min(window.devicePixelRatio, 2) }, uMaxPx: { value: maxPx } },
    });

  const cloud = (count: number, place: (i: number, r: () => number) => { p: number[]; c: number[]; s: number }, blending: THREE.Blending, seed: number, order: number, maxPx: number) => {
    const r = rng(seed);
    const pos = new Float32Array(count * 3), col = new Float32Array(count * 4), size = new Float32Array(count), when = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const { p, c, s } = place(i, r);
      pos.set(p, i * 3);
      col.set(c, i * 4);
      size[i] = s;
      when[i] = Math.min(1, Math.hypot(p[0], p[2]) / 200) * 0.8; // forms from the middle out
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("aColor", new THREE.BufferAttribute(col, 4));
    g.setAttribute("aSize", new THREE.BufferAttribute(size, 1));
    g.setAttribute("aSeed", new THREE.BufferAttribute(when, 1));
    const m = pointsMaterial(blending, maxPx);
    materials.push(m);
    const pts = new THREE.Points(g, m);
    pts.renderOrder = order;
    group.add(pts);
  };

  const onArm = (r: () => number, spread: number, shift = 0) => {
    const t = Math.pow(r(), 0.85) * 1.1 - 0.05;
    const arm = r() < 0.5 ? 0 : 1;
    const a = armAngle(t, arm) + shift + gauss(r) * spread;
    const rad = INNER + (OUTER - INNER) * t + gauss(r) * 6;
    return { x: Math.cos(a) * rad, z: Math.sin(a) * rad, t };
  };

  // 2. dust lanes: dark, soft, along the inner (trailing) edge of each arm
  cloud(9000, (_, r) => {
    const { x, z } = onArm(r, 0.07, -0.13);
    return { p: [x, gauss(r) * 1.2, z], c: [0.012, 0.008, 0.006, 0.55], s: 7 + r() * 7 };
  }, THREE.NormalBlending, 21, 1, 60);

  // 3. resolved stars
  const warm = new THREE.Color(1.0, 0.82, 0.6), blue = new THREE.Color(0.62, 0.72, 1.0), white = new THREE.Color(1, 1, 1);
  cloud(60000, (i, r) => {
    let x: number, y: number, z: number;
    if (i < 11000) {
      const rad = Math.abs(gauss(r)) * 11;
      const a = r() * Math.PI * 2;
      x = Math.cos(a) * rad; z = Math.sin(a) * rad; y = gauss(r) * 4.5 * Math.exp(-rad / 18);
    } else if (i < 50000) {
      const p = onArm(r, 0.2);
      x = p.x; z = p.z; y = gauss(r) * 2.2;
    } else {
      const rad = INNER * 0.5 + r() * OUTER * 1.15; // the faint disc between the arms
      const a = r() * Math.PI * 2;
      x = Math.cos(a) * rad; z = Math.sin(a) * rad; y = gauss(r) * 3;
    }
    const d = Math.hypot(x, z);
    const c = warm.clone().lerp(blue, Math.min(1, Math.max(0, (d - 12) / 70))).lerp(white, r() * 0.4);
    const bright = Math.pow(r(), 3);
    const b = (0.3 + bright * 1.5) * (d < 14 ? 0.6 : 1);
    return { p: [x, y, z], c: [c.r * b, c.g * b, c.b * b, 1], s: 0.45 + bright * 1.4 };
  }, THREE.AdditiveBlending, 7, 2, 3.2);

  // 4. star-forming clouds: small pink knots, each a cluster around a point on an arm
  const pink = [1.0, 0.36, 0.52];
  let knot = { x: 0, z: 0 };
  cloud(900, (i, r) => {
    if (i % 45 === 0) {
      const p = onArm(r, 0.05);
      knot = { x: p.x, z: p.z };
    }
    const k = 0.5 + r() * 0.5;
    return { p: [knot.x + gauss(r) * 1.6, gauss(r) * 0.6, knot.z + gauss(r) * 1.6], c: [pink[0] * k, pink[1] * k, pink[2] * k, 0.32], s: 1.6 + r() * 2.4 };
  }, THREE.AdditiveBlending, 33, 3, 40);

  return { group, materials };
}
