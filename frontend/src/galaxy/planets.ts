// Realistic planets: each topic gets a real kind of world, wrapped in real surface maps made from NASA spacecraft
// images (Solar System Scope, CC BY 4.0; fetched by scripts/get-textures.mjs). If a map is missing, the shader
// draws a stand-in of the same kind, so the galaxy always works.
//   gas     banded giants like Jupiter, with a storm   (the biggest news topics)
//   ringed  giants like Saturn, with lit, shadowed rings
//   ice     smooth blue giants like Neptune and Uranus
//   terra   Earth-like: oceans, land, ice caps, drifting clouds
//   desert  rust-red like Mars, with dark plains and small polar caps
//   rock    grey and cratered, airless, like the Moon or Mercury
import * as THREE from "three";

export type Kind = "gas" | "ringed" | "ice" | "terra" | "desert" | "rock";
const KIND_ID: Record<Kind, number> = { gas: 0, ringed: 1, ice: 2, terra: 3, desert: 4, rock: 5 };

interface Look {
  kind: Kind;
  colors: [string, string, string];
  atmosphere?: string;
  haze?: number;
  map?: string;   // surface map file in public/textures
  turn?: number;  // how far round the map is turned (0-1), so two planets sharing a map show different sides
  tint?: string;  // a gentle colour shift, so two planets sharing a map aren't twins
  earth?: boolean; // add city lights at night, moving clouds and sea glint
}

// Planet type and colours for each topic (colours from real planets, kept natural rather than bright)
const LOOKS: Record<string, Look> = {
  newspolitics: { kind: "gas", colors: ["#c9a77c", "#8a5a3c", "#eadfc8"], atmosphere: "#d9c3a0", haze: 0.35, map: "2k_jupiter.jpg" },
  newsus: { kind: "gas", colors: ["#d6c4a2", "#a07850", "#6f4a32"], atmosphere: "#d9c3a0", haze: 0.35, map: "2k_jupiter.jpg", turn: 0.5, tint: "#f4e2cc" },
  newsworld: { kind: "gas", colors: ["#bba78c", "#7d6a58", "#e4d8c2"], atmosphere: "#cdbfa8", haze: 0.35, map: "2k_saturn.jpg", turn: 0.3, tint: "#e8e0d8" },
  sports: { kind: "gas", colors: ["#c8ae86", "#9b6b4a", "#efe3cf"], atmosphere: "#dcc6a2", haze: 0.35, map: "2k_jupiter.jpg", turn: 0.25, tint: "#ffe9d6" },
  finance: { kind: "ringed", colors: ["#e3cfa0", "#b99a62", "#f2e8cc"], atmosphere: "#ecd9ad", haze: 0.3, map: "2k_saturn.jpg" },
  music: { kind: "ringed", colors: ["#d4c2a8", "#a08870", "#ece2d0"], atmosphere: "#ddd0bb", haze: 0.3, map: "2k_saturn.jpg", turn: 0.6, tint: "#efe6f0" },
  newsscienceandtechnology: { kind: "ice", colors: ["#4a78bd", "#2c4f8f", "#7fa6dc"], atmosphere: "#7fb4ff", haze: 0.8, map: "2k_neptune.jpg" },
  weather: { kind: "ice", colors: ["#a3d6da", "#7cbcc4", "#c9e8ea"], atmosphere: "#a6e6f0", haze: 0.8, map: "2k_uranus.jpg" },
  health: { kind: "ice", colors: ["#7fb2c8", "#56879e", "#b4d6e3"], atmosphere: "#9ad2ee", haze: 0.75, map: "2k_uranus.jpg", turn: 0.4, tint: "#cfe6f2" },
  travel: { kind: "terra", colors: ["#1d3f6e", "#5b6b3a", "#8f7d5a"], atmosphere: "#6fa8ff", haze: 0.9, map: "2k_earth_daymap.jpg", earth: true },
  lifestyle: { kind: "terra", colors: ["#20506a", "#6b7a45", "#a39070"], atmosphere: "#79b2ff", haze: 0.9, map: "2k_earth_daymap.jpg", turn: 0.45, earth: true },
  foodanddrink: { kind: "ice", colors: ["#d9c08a", "#b8995e", "#efe0b8"], atmosphere: "#f0d9a0", haze: 0.7, map: "2k_venus_atmosphere.jpg" },
  newscrime: { kind: "desert", colors: ["#b5603a", "#6e3420", "#d99a6a"], atmosphere: "#e0a070", haze: 0.3, map: "2k_mars.jpg" },
  newsopinion: { kind: "desert", colors: ["#a8744f", "#6a4630", "#caa27c"], atmosphere: "#d8b08a", haze: 0.25, map: "2k_venus_surface.jpg" },
  autos: { kind: "desert", colors: ["#9e5c40", "#5e3424", "#c88a64"], atmosphere: "#d09070", haze: 0.25, map: "2k_makemake_fictional.jpg" },
  news: { kind: "rock", colors: ["#8a8580", "#4f4b47", "#b2aca4"], map: "2k_moon.jpg" },
  video: { kind: "rock", colors: ["#8c8276", "#514a42", "#b5aa9b"], map: "2k_mercury.jpg" },
  tv: { kind: "rock", colors: ["#7f8288", "#474a50", "#a9adb4"], map: "2k_ceres_fictional.jpg" },
  movies: { kind: "rock", colors: ["#958b80", "#57504a", "#bcb2a6"], map: "2k_haumea_fictional.jpg" },
  entertainment: { kind: "rock", colors: ["#8d877c", "#4d4942", "#b7b0a3"], map: "2k_eris_fictional.jpg" },
};

export function lookFor(g: string): Look {
  return LOOKS[g] ?? { kind: "rock", colors: ["#8a8580", "#4f4b47", "#b2aca4"] };
}

const NOISE = /* glsl */ `
  float hash(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 45.164))) * 43758.5453); }
  float noise(vec3 p) {
    vec3 i = floor(p); vec3 f = fract(p);
    f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
               mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
  }
  float fbm(vec3 p) {
    float s = 0.0, a = 0.5;
    for (int i = 0; i < 6; i++) { s += a * noise(p); p = p * 2.03 + vec3(17.1, 9.2, 4.7); a *= 0.5; }
    return s;
  }
`;

const surfaceVertex = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vLocal;
  varying vec3 vNormalW;
  varying vec3 vPosW;
  void main() {
    vUv = uv;
    vLocal = normalize(position);
    vec4 w = modelMatrix * vec4(position, 1.0);
    vPosW = w.xyz;
    vNormalW = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * w;
  }
`;

const surfaceFragment = /* glsl */ `
  uniform int uKind;
  uniform vec3 uA;
  uniform vec3 uB;
  uniform vec3 uC;
  uniform vec3 uLight;
  uniform float uSeed;
  uniform float uTime;
  uniform float uHover;
  uniform float uDevelop;
  uniform sampler2D uMap;
  uniform sampler2D uNight;
  uniform float uHasMap;
  uniform float uHasNight;
  uniform float uEarth;
  uniform float uTurn;
  uniform vec3 uTint;
  varying vec2 vUv;
  varying vec3 vLocal;
  varying vec3 vNormalW;
  varying vec3 vPosW;
  ${NOISE}

  vec3 surface(vec3 p, out float wet) {
    wet = 0.0;
    vec3 q = p + uSeed;
    if (uKind <= 1) {
      // gas giant: latitude bands, stretched and torn by turbulence, plus one great storm
      float turb = fbm(vec3(p.x * 2.0, p.y * 9.0, p.z * 2.0) + uSeed) - 0.5;
      float lat = p.y + turb * 0.12;
      float bands = sin(lat * 17.0 + uSeed) * 0.5 + 0.5;
      float fine = fbm(vec3(lat * 40.0, p.x * 0.6 + uSeed, p.z * 0.6));
      vec3 c = mix(uB, uA, smoothstep(0.2, 0.8, bands));
      c = mix(c, uC, smoothstep(0.55, 0.85, fine) * 0.55);
      vec3 spot = normalize(vec3(0.55, -0.32, 0.77));
      float d = length((p - spot) * vec3(1.0, 2.4, 1.0)) + (fbm(p * 8.0 + uSeed) - 0.5) * 0.06;
      c = mix(c, uB * 1.25, smoothstep(0.2, 0.1, d) * 0.85);
      return c;
    }
    if (uKind == 2) {
      // ice giant: almost featureless, faint bands and a few pale clouds
      float w = fbm(q * 2.5);
      float b = sin(p.y * 6.0 + w * 2.0) * 0.5 + 0.5;
      vec3 c = mix(uB, uA, 0.55 + 0.25 * b);
      c = mix(c, uC, smoothstep(0.68, 0.8, fbm(vec3(p.x * 3.0, p.y * 14.0, p.z * 3.0) + uSeed * 2.0)) * 0.6);
      return c;
    }
    if (uKind == 3) {
      // Earth-like: continents from noise, shallow seas lighter, mountains, polar ice
      float h = fbm(q * 1.8);
      float land = smoothstep(0.52, 0.535, h);
      vec3 sea = mix(uA * 0.55, uA * 1.25, smoothstep(0.38, 0.52, h));
      float rough = fbm(q * 7.0);
      vec3 ground = mix(uB, uC, smoothstep(0.45, 0.7, rough + (h - 0.55) * 1.5));
      vec3 c = mix(sea, ground, land);
      float ice = smoothstep(0.78, 0.86, abs(p.y) + (rough - 0.5) * 0.2);
      c = mix(c, vec3(0.9, 0.93, 0.96), ice);
      wet = (1.0 - land) * (1.0 - ice);
      return c;
    }
    if (uKind == 4) {
      // desert world: rusty dust, darker basalt plains, canyons, small polar caps
      float h = fbm(q * 2.6);
      float plains = smoothstep(0.5, 0.62, fbm(q * 1.4 + 3.0));
      vec3 c = mix(uC, uA, smoothstep(0.3, 0.7, h));
      c = mix(c, uB, plains * 0.65);
      float canyon = 1.0 - smoothstep(0.0, 0.03, abs(fbm(q * 3.5 + 7.0) - 0.5));
      c *= 1.0 - canyon * 0.35;
      c = mix(c, vec3(0.92, 0.9, 0.88), smoothstep(0.9, 0.95, abs(p.y)));
      return c;
    }
    // airless rock: mottled grey, dark lowlands, bright fresh craters
    float h = fbm(q * 3.0);
    vec3 c = mix(uB, uA, smoothstep(0.35, 0.65, h));
    float maria = smoothstep(0.55, 0.62, fbm(q * 1.3 + 11.0));
    c = mix(c, uB * 0.8, maria * 0.6);
    float crater = 1.0 - smoothstep(0.0, 0.06, abs(noise(q * 14.0) - 0.75));
    c = mix(c, uC, crater * 0.35);
    c *= 0.9 + 0.2 * noise(q * 40.0);
    return c;
  }

  void main() {
    vec3 n = normalize(vNormalW);
    vec3 L = normalize(uLight - vPosW);
    vec3 V = normalize(cameraPosition - vPosW);
    float wet;
    vec3 c = surface(vLocal, wet);
    vec2 uv = vec2(fract(vUv.x + uTurn), vUv.y);
    if (uHasMap > 0.5) {
      c = texture2D(uMap, uv).rgb * uTint;
      // the sea is where the map is blue and dark: that's where sunlight glints
      wet = uEarth * smoothstep(0.02, 0.08, c.b - c.r) * (1.0 - smoothstep(0.25, 0.4, c.g));
    }
    float ndl = dot(n, L);
    // soft day/night line: real planets fade through twilight rather than switching off
    float day = smoothstep(-0.12, 0.3, ndl) * (0.25 + 0.75 * max(ndl, 0.0));

    // drawn clouds only for stand-in Earth-like worlds (real Earths get their own cloud layer)
    if (uKind == 3 && uHasMap < 0.5) {
      float cl = smoothstep(0.5, 0.72, fbm(vLocal * 3.2 + vec3(uTime * 0.004, 0.0, uSeed + 9.0)));
      c = mix(c, vec3(0.95), cl * 0.9);
      wet *= 1.0 - cl;
    }
    float glint = pow(max(dot(reflect(-L, n), V), 0.0), 60.0) * wet * 0.8;
    vec3 col = c * day * 1.25 + vec3(1.0, 0.95, 0.85) * glint * step(0.0, ndl);
    // city lights on the night side of Earth-like worlds
    if (uHasNight > 0.5) col += texture2D(uNight, uv).rgb * vec3(1.0, 0.8, 0.55) * 1.3 * (1.0 - smoothstep(-0.2, 0.05, ndl));
    col += c * 0.01;                        // faint light from the rest of the galaxy on the night side
    col += c * uHover * 0.12;
    gl_FragColor = vec4(col, uDevelop);
  }
`;

// a thin shell of air: glows at the edge, only on the sunlit side
const airFragment = /* glsl */ `
  uniform vec3 uAir;
  uniform vec3 uLight;
  uniform float uStrength;
  uniform float uDevelop;
  varying vec3 vNormalW;
  varying vec3 vPosW;
  varying vec3 vLocal;
  void main() {
    vec3 n = normalize(vNormalW);
    vec3 V = normalize(cameraPosition - vPosW);
    vec3 L = normalize(uLight - vPosW);
    float edge = pow(1.0 - max(dot(n, V), 0.0), 2.6);
    float lit = smoothstep(-0.35, 0.4, dot(n, L));
    gl_FragColor = vec4(uAir * edge * lit * uStrength * uDevelop, 1.0);
  }
`;

// clouds over Earth-like worlds: the cloud map's brightness is how thick the cloud is; lit by the core
const cloudFragment = /* glsl */ `
  uniform sampler2D uClouds;
  uniform vec3 uLight;
  uniform float uTime;
  uniform float uTurn;
  uniform float uDevelop;
  varying vec2 vUv;
  varying vec3 vNormalW;
  varying vec3 vPosW;
  varying vec3 vLocal;
  void main() {
    vec2 uv = vec2(fract(vUv.x + uTurn + uTime * 0.0015), vUv.y);
    float cover = texture2D(uClouds, uv).r;
    float ndl = dot(normalize(vNormalW), normalize(uLight - vPosW));
    float day = smoothstep(-0.12, 0.3, ndl) * (0.25 + 0.75 * max(ndl, 0.0));
    gl_FragColor = vec4(vec3(1.0) * day * 1.2, cover * 0.9 * uDevelop);
  }
`;

// rings: fine bands with gaps, lit from the core, with the planet's shadow falling across them
const ringVertex = /* glsl */ `
  varying vec3 vLocal;
  varying vec3 vPosW;
  void main() {
    vLocal = position;
    vec4 w = modelMatrix * vec4(position, 1.0);
    vPosW = w.xyz;
    gl_Position = projectionMatrix * viewMatrix * w;
  }
`;

const ringFragment = /* glsl */ `
  uniform vec3 uA;
  uniform vec3 uC;
  uniform vec3 uLight;
  uniform vec3 uCenter;
  uniform float uRadius;
  uniform float uInner;
  uniform float uOuter;
  uniform float uSeed;
  uniform float uDevelop;
  uniform sampler2D uRing;
  uniform float uHasRing;
  varying vec3 vLocal;
  varying vec3 vPosW;
  ${NOISE}
  void main() {
    float r = length(vLocal.xy);
    float t = (r - uInner) / (uOuter - uInner);
    float bands = noise(vec3(r * 22.0, uSeed, 0.0)) * 0.6 + noise(vec3(r * 70.0, uSeed, 1.0)) * 0.4;
    float gap = smoothstep(0.03, 0.0, abs(t - 0.62)) + smoothstep(0.015, 0.0, abs(t - 0.86)) * 0.8 + smoothstep(0.2, 0.0, t) * 0.5;
    float alpha = smoothstep(0.0, 0.06, t) * smoothstep(1.0, 0.9, t) * (0.25 + 0.75 * bands) * (1.0 - gap);
    vec3 c = mix(uC, uA, bands);
    if (uHasRing > 0.5) {
      // the real ring photo: a strip running from the inner edge to the outer edge
      vec4 strip = texture2D(uRing, vec2(clamp(t, 0.0, 1.0), 0.5));
      c = strip.rgb;
      alpha = strip.a * 1.3;
    }
    // is this bit of ring in the planet's shadow?
    vec3 L = normalize(uLight - vPosW);
    vec3 toC = uCenter - vPosW;
    float along = dot(toC, L);
    float miss = length(toC - L * along);
    float shadow = along > 0.0 ? smoothstep(uRadius * 0.96, uRadius * 1.04, miss) : 1.0;
    gl_FragColor = vec4(c * (0.25 + 0.85 * shadow), clamp(alpha, 0.0, 1.0) * 0.62 * uDevelop);
  }
`;

export interface PlanetBody {
  group: THREE.Group;
  spin: THREE.Group; // turns on the planet's own axis
  pickable: THREE.Mesh;
  materials: THREE.ShaderMaterial[];
  hover: (on: boolean) => void;
}

// one loader and one copy of each image, however many planets share it
const loader = new THREE.TextureLoader();
const cache = new Map<string, Promise<THREE.Texture>>();
function texture(file: string): Promise<THREE.Texture> {
  if (!cache.has(file)) {
    cache.set(file, new Promise((resolve, reject) =>
      loader.load(import.meta.env.BASE_URL + "textures/" + file, (t) => {
        t.colorSpace = THREE.SRGBColorSpace;
        t.anisotropy = 8;
        resolve(t);
      }, undefined, reject)));
  }
  return cache.get(file)!;
}
// apply a map when (and if) it arrives; until then, and if it never does, the drawn stand-in shows
function whenLoaded(file: string, use: (t: THREE.Texture) => void): void {
  texture(file).then(use).catch(() => undefined);
}

export function makePlanet(g: string, radius: number, seed: number, develop: number): PlanetBody {
  const look = lookFor(g);
  const [a, b, c] = look.colors.map((h) => new THREE.Color(h));
  const group = new THREE.Group();
  const spin = new THREE.Group();
  spin.rotation.z = (look.kind === "ice" ? 0.5 : 0.25) * Math.sin(seed * 3.1); // axial tilt
  group.add(spin);
  const materials: THREE.ShaderMaterial[] = [];
  const shared = { uLight: { value: new THREE.Vector3() }, uDevelop: { value: develop }, uTime: { value: 0 } };
  const turn = { value: look.turn ?? 0 };

  const surface = new THREE.ShaderMaterial({
    vertexShader: surfaceVertex, fragmentShader: surfaceFragment, transparent: true,
    uniforms: {
      ...shared, uKind: { value: KIND_ID[look.kind] }, uA: { value: a }, uB: { value: b }, uC: { value: c }, uSeed: { value: seed },
      uHover: { value: 0 }, uMap: { value: null }, uNight: { value: null }, uHasMap: { value: 0 }, uHasNight: { value: 0 },
      uEarth: { value: look.earth ? 1 : 0 }, uTurn: turn, uTint: { value: new THREE.Color(look.tint ?? "#ffffff") },
    },
  });
  materials.push(surface);
  const body = new THREE.Mesh(new THREE.SphereGeometry(radius, 128, 96), surface);
  body.renderOrder = 4; // after the galaxy's glow, so the glow doesn't wash over the planet
  spin.add(body);
  if (look.map) whenLoaded(look.map, (t) => { surface.uniforms.uMap.value = t; surface.uniforms.uHasMap.value = 1; });

  if (look.earth) {
    whenLoaded("2k_earth_nightmap.jpg", (t) => { surface.uniforms.uNight.value = t; surface.uniforms.uHasNight.value = 1; });
    const clouds = new THREE.ShaderMaterial({
      vertexShader: surfaceVertex, fragmentShader: cloudFragment, transparent: true, depthWrite: false,
      uniforms: { ...shared, uClouds: { value: null }, uTurn: turn },
    });
    const shell = new THREE.Mesh(new THREE.SphereGeometry(radius * 1.008, 96, 64), clouds);
    shell.renderOrder = 5;
    shell.visible = false; // until the cloud map arrives
    spin.add(shell);
    materials.push(clouds);
    whenLoaded("2k_earth_clouds.jpg", (t) => { clouds.uniforms.uClouds.value = t; shell.visible = true; });
  }

  if (look.atmosphere) {
    const air = new THREE.ShaderMaterial({
      vertexShader: surfaceVertex, fragmentShader: airFragment, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      uniforms: { ...shared, uAir: { value: new THREE.Color(look.atmosphere) }, uStrength: { value: (look.haze ?? 0.5) * 1.6 } },
    });
    materials.push(air);
    const shell = new THREE.Mesh(new THREE.SphereGeometry(radius * 1.035, 64, 48), air);
    shell.renderOrder = 6;
    spin.add(shell);
  }

  if (look.kind === "ringed") {
    const inner = radius * 1.25, outer = radius * 2.3;
    const ring = new THREE.ShaderMaterial({
      vertexShader: ringVertex, fragmentShader: ringFragment, transparent: true, depthWrite: false, side: THREE.DoubleSide,
      uniforms: {
        ...shared, uA: { value: a }, uC: { value: b }, uCenter: { value: new THREE.Vector3() }, uRadius: { value: radius },
        uInner: { value: inner }, uOuter: { value: outer }, uSeed: { value: seed }, uRing: { value: null }, uHasRing: { value: 0 },
      },
    });
    materials.push(ring);
    whenLoaded("2k_saturn_ring_alpha.png", (t) => { ring.uniforms.uRing.value = t; ring.uniforms.uHasRing.value = 1; });
    const mesh = new THREE.Mesh(new THREE.RingGeometry(inner, outer, 180, 1), ring);
    mesh.rotation.x = -Math.PI / 2; // rings lie round the planet's equator, so they share its tilt
    mesh.renderOrder = 5;
    spin.add(mesh);
  }

  return {
    group, spin, pickable: body, materials,
    hover: (on) => (surface.uniforms.uHover.value = on ? 1 : 0),
  };
}

// keep each planet's light pointing at the galaxy's core, the ring shadow on the right spot, and turn it slowly
export function updatePlanet(p: PlanetBody, light: THREE.Vector3, time: number, develop: number, dt: number): void {
  const center = p.group.getWorldPosition(new THREE.Vector3());
  for (const child of p.spin.children) {
    if (child instanceof THREE.Mesh && child.geometry instanceof THREE.SphereGeometry) child.rotation.y += dt * 0.03; // a slow day
  }
  for (const m of p.materials) {
    m.uniforms.uLight.value.copy(light);
    m.uniforms.uDevelop.value = develop;
    m.uniforms.uTime.value = time;
    if (m.uniforms.uCenter) m.uniforms.uCenter.value.copy(center);
  }
}
