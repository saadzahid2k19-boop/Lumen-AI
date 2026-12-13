// The galaxy: a spiral of star dust, a planet for every topic, and every story a star in its planet's swarm.
// Plain three.js (no React inside): all 2,000 story stars are one draw call; React only draws the panels.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import type { Article } from "../model/feed";
import { computeLayout, type Layout, type Planet } from "./layout";
import { milkyWay } from "./milkyway";
import { makePlanet, updatePlanet, type PlanetBody } from "./planets";

export const STATE = { plain: 0, feed: 1, explored: 2, read: 3 } as const;

export interface GalaxyEvents {
  hoverStory: (i: number | null, x: number, y: number) => void;
  hoverPlanet: (p: Planet | null, x: number, y: number) => void;
  selectStory: (i: number) => void;
  selectPlanet: (p: Planet) => void;
}

const SPIN = 0.006; // radians a second: the galaxy turns, slowly

// Story stars. Every story you can open is drawn as a marker: a bright point inside a thin ring, warm white,
// so it can't be confused with the galaxy's background stars (plain bluish dots that only decorate).
// From far away, a planet's stories are tiny specks; visit the planet and they become markers you can press.
const starVertex = /* glsl */ `
  attribute float aState;
  attribute float aBait;
  attribute float aSeed;
  attribute float aSteady;
  attribute float aFocus;
  attribute float aHover;
  attribute float aPlanet;
  uniform float uTime;
  uniform float uDevelop;
  uniform float uPixelRatio;
  uniform float uMotion;
  uniform float uFocusPlanet;
  varying vec3 vColor;
  varying float vAlpha;
  varying float vRing;
  varying float vHover;
  varying float vMarker;

  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    float appear = smoothstep(aSeed * 0.7 + 0.2, aSeed * 0.7 + 0.3, uDevelop);

    // linear-light colours (the whole picture is converted for the screen at the end)
    vec3 story = vec3(1.0, 0.86, 0.62);
    vec3 amber = vec3(1.6, 0.62, 0.09);
    vec3 cyan  = vec3(0.4, 0.85, 1.15);
    vec3 red   = vec3(1.3, 0.1, 0.13);
    vec3 white = vec3(1.1, 1.1, 1.1);

    bool visiting = uFocusPlanet > -0.5 && abs(aPlanet - uFocusPlanet) < 0.5;
    bool lit = aState > 0.5;
    vMarker = (visiting || lit) ? 1.0 : 0.0;

    vec3 c = story;
    float a = vMarker > 0.5 ? 1.0 : 0.45;
    if (aState > 0.5 && aState < 1.5) c = amber;
    else if (aState > 1.5 && aState < 2.5) c = cyan;
    else if (aState > 2.5) c = white;

    // while visiting a planet, other planets' plain stories fade right back
    if (uFocusPlanet > -0.5 && !visiting && !lit) a *= 0.25;

    // clickbait buzzes like a failing neon tube: mostly on, with short drop-outs. A rewrite steadies it.
    float drop = 0.0;
    if (aBait > 0.5 && aSteady < 0.5) {
      c = mix(c, red, lit ? 0.35 : 0.8);
      float t = uTime * (5.0 + aSeed * 6.0) + aSeed * 37.0;
      float n = fract(sin(floor(t) * 12.9898 + aSeed * 78.233) * 43758.5453);
      drop = step(0.82, n) * uMotion;
    }

    vColor = c;
    vAlpha = appear * a * (1.0 - drop * 0.8);
    vRing = aFocus;
    vHover = aHover;
    if (vMarker > 0.5) {
      // markers keep the same size on screen, near or far, so they're always easy to hit
      gl_PointSize = (13.0 + aHover * 7.0 + aFocus * 9.0 + (lit ? 2.0 : 0.0)) * uPixelRatio;
    } else {
      gl_PointSize = clamp(1.2 * (210.0 / -mv.z), 1.2, 3.0) * uPixelRatio;
    }
  }
`;

const starFragment = /* glsl */ `
  varying vec3 vColor;
  varying float vAlpha;
  varying float vRing;
  varying float vHover;
  varying float vMarker;
  void main() {
    vec2 p = gl_PointCoord - 0.5;
    float d = length(p);
    if (d > 0.5) discard;
    if (vMarker > 0.5) {
      float core = smoothstep(0.15, 0.07, d);
      float ring = smoothstep(0.075, 0.02, abs(d - 0.34)) * (0.7 + 0.3 * vHover);
      float chosen = vRing * smoothstep(0.06, 0.0, abs(d - 0.46));
      float alpha = max(max(core, ring), chosen);
      gl_FragColor = vec4(vColor * (core * 1.5 + ring) + vec3(chosen), alpha * vAlpha);
    } else {
      float a = smoothstep(0.5, 0.0, d);
      gl_FragColor = vec4(vColor, a * a * vAlpha);
    }
  }
`;

export class Galaxy {
  readonly layout: Layout;
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private world = new THREE.Group(); // everything that turns with the galaxy
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private stars: THREE.Points;
  private starGeo = new THREE.BufferGeometry();
  private starMat: THREE.ShaderMaterial;
  private skyMats: THREE.ShaderMaterial[] = [];
  private bodies: PlanetBody[] = [];
  private planetMeshes: THREE.Mesh[] = [];
  private composer: EffectComposer;
  private links: THREE.LineSegments;
  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2(2, 2);
  private clock = new THREE.Clock();
  private frameId = 0;
  private follow: (() => THREE.Vector3) | null = null; // what the camera is flying to (it moves as the galaxy turns)
  private followDistance: number | null = null;
  private downAt = { x: 0, y: 0 };
  private developStart: number;
  private reduceMotion: boolean;
  private resizeObserver: ResizeObserver;
  private labels: HTMLDivElement[] = [];
  private hoveredPlanet: number | null = null;
  private hoveredStar: number | null = null;
  private focusedPlanet: number | null = null;

  constructor(private host: HTMLElement, labelLayer: HTMLElement, articles: Article[], vectors: Float32Array, dim: number, private events: GalaxyEvents) {
    this.reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.developStart = this.reduceMotion ? -1 : 0; // the galaxy forms as soon as it appears
    this.layout = computeLayout(articles, vectors, dim);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 1);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping; // film-like handling of very bright light
    this.renderer.toneMappingExposure = 1.05;
    host.appendChild(this.renderer.domElement);

    this.camera = new THREE.PerspectiveCamera(45, 1, 0.3, 5000);
    this.camera.position.set(0, 250, 290);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 12;
    this.controls.maxDistance = 650;
    this.scene.add(this.world);

    const develop = this.reduceMotion ? 1 : 0;
    const sky = milkyWay(develop);
    this.skyMats = sky.materials;
    this.world.add(sky.group);
    this.scene.add(this.farStars());

    // planets
    for (const p of this.layout.planets) {
      const body = makePlanet(p.g, p.radius, p.index * 1.37 + 0.5, develop);
      body.group.position.set(...p.center);
      body.pickable.userData.planet = p.index;
      this.bodies.push(body);
      this.planetMeshes.push(body.pickable);
      this.world.add(body.group);
      const label = document.createElement("div");
      label.className = "planet-label";
      label.textContent = p.name;
      labelLayer.appendChild(label);
      this.labels.push(label);
    }

    // story stars
    const n = articles.length;
    const bait = new Float32Array(n), seed = new Float32Array(n), planet = new Float32Array(n);
    articles.forEach((a, i) => {
      bait[i] = a.clickbait >= 0.5 ? 1 : 0;
      seed[i] = ((i * 2654435761) % 1000) / 1000;
      planet[i] = this.layout.planetOf[i];
    });
    this.starGeo.setAttribute("position", new THREE.BufferAttribute(this.layout.stars, 3));
    this.starGeo.setAttribute("aBait", new THREE.BufferAttribute(bait, 1));
    this.starGeo.setAttribute("aSeed", new THREE.BufferAttribute(seed, 1));
    this.starGeo.setAttribute("aPlanet", new THREE.BufferAttribute(planet, 1));
    for (const name of ["aState", "aSteady", "aFocus", "aHover"]) this.starGeo.setAttribute(name, new THREE.BufferAttribute(new Float32Array(n), 1));
    this.starMat = new THREE.ShaderMaterial({
      vertexShader: starVertex, fragmentShader: starFragment, transparent: true, depthWrite: false,
      uniforms: {
        uTime: { value: 0 }, uDevelop: { value: develop }, uPixelRatio: { value: this.renderer.getPixelRatio() },
        uMotion: { value: this.reduceMotion ? 0 : 1 }, uFocusPlanet: { value: -1 },
      },
    });
    this.stars = new THREE.Points(this.starGeo, this.starMat);
    this.stars.renderOrder = 6; // story stars draw over the dust
    this.world.add(this.stars);
    this.raycaster.params.Points = { threshold: 1.1 };

    // "because you read" threads
    this.links = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xf2a541, transparent: true, opacity: 0.4 }));
    this.links.renderOrder = 6;
    this.world.add(this.links);

    const el = this.renderer.domElement;
    el.addEventListener("pointermove", this.onMove);
    el.addEventListener("pointerdown", this.onDown);
    el.addEventListener("pointerup", this.onUp);
    el.addEventListener("pointerleave", this.onLeave);
    // a camera-like glow around bright light: the core, the feed's stars, sunlit edges
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.composer.addPass(new UnrealBloomPass(new THREE.Vector2(256, 256), 0.6, 0.45, 0.82));
    this.composer.addPass(new OutputPass());

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(host);
    this.resize();
    this.loop();
  }

  // faraway stars all around, so the black has depth
  private farStars(): THREE.Points {
    const rng = mulberry(5);
    const pts: number[] = [];
    for (let i = 0; i < 2500; i++) {
      const u = rng() * 2 - 1, a = rng() * Math.PI * 2, r = 1400 + rng() * 600;
      pts.push(r * Math.sqrt(1 - u * u) * Math.cos(a), r * u, r * Math.sqrt(1 - u * u) * Math.sin(a));
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    return new THREE.Points(g, new THREE.PointsMaterial({ color: 0xc8d2e6, size: 1.2, sizeAttenuation: false, transparent: true, opacity: 0.55 }));
  }

  setStates(feed: number[], explored: number[], read: number[]): void {
    const state = this.starGeo.getAttribute("aState") as THREE.BufferAttribute;
    (state.array as Float32Array).fill(STATE.plain);
    for (const i of read) state.setX(i, STATE.read);
    for (const i of feed) state.setX(i, STATE.feed);
    for (const i of explored) state.setX(i, STATE.explored);
    state.needsUpdate = true;
  }

  setLinks(pairs: [number, number][]): void {
    const pts = new Float32Array(pairs.length * 6);
    const s = this.layout.stars;
    pairs.forEach(([a, b], k) => {
      pts.set(s.subarray(a * 3, a * 3 + 3), k * 6);
      pts.set(s.subarray(b * 3, b * 3 + 3), k * 6 + 3);
    });
    this.links.geometry.dispose();
    this.links.geometry = new THREE.BufferGeometry();
    this.links.geometry.setAttribute("position", new THREE.BufferAttribute(pts, 3));
  }

  setSteady(ids: number[]): void {
    const steady = this.starGeo.getAttribute("aSteady") as THREE.BufferAttribute;
    (steady.array as Float32Array).fill(0);
    for (const i of ids) steady.setX(i, 1);
    steady.needsUpdate = true;
  }

  private worldOf(local: THREE.Vector3): THREE.Vector3 {
    return local.clone().applyMatrix4(this.world.matrixWorld);
  }

  focusStory(i: number | null): void {
    const focus = this.starGeo.getAttribute("aFocus") as THREE.BufferAttribute;
    (focus.array as Float32Array).fill(0);
    if (i !== null) {
      focus.setX(i, 1);
      const local = new THREE.Vector3().fromArray(this.layout.stars, i * 3);
      this.follow = () => this.worldOf(local);
      this.followDistance = Math.min(this.camera.position.distanceTo(this.controls.target), 48);
    }
    focus.needsUpdate = true;
  }

  focusPlanet(index: number | null): void {
    this.focusedPlanet = index;
    this.starMat.uniforms.uFocusPlanet.value = index ?? -1;
    if (index === null) {
      this.follow = () => new THREE.Vector3(0, 0, 0);
      this.followDistance = 390;
      return;
    }
    const p = this.layout.planets[index];
    const local = new THREE.Vector3(...p.center);
    this.follow = () => this.worldOf(local);
    this.followDistance = p.radius * 4.2 + 18;
  }

  // exploration: pull back to show the galaxy the new stories come from
  pullBack(share: number): void {
    if (this.focusedPlanet !== null) return;
    this.follow = () => new THREE.Vector3(0, 0, 0);
    this.followDistance = 300 + share * 240;
  }

  zoom(factor: number): void {
    const target = this.controls.target.clone();
    const d = THREE.MathUtils.clamp(this.camera.position.distanceTo(target) * factor, this.controls.minDistance, this.controls.maxDistance);
    this.follow = () => target;
    this.followDistance = d;
  }

  private resize(): void {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    this.renderer.setSize(w, h, false);
    this.composer.setPixelRatio(this.renderer.getPixelRatio());
    this.composer.setSize(w, h);
    this.camera.aspect = w / Math.max(h, 1);
    this.camera.updateProjectionMatrix();
  }

  private setPointer(e: PointerEvent): void {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  }

  // a planet wins unless a story star is clearly in front of it, or you're already visiting that planet
  private pick(): { star: number | null; planet: number | null } {
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const distance = this.camera.position.distanceTo(this.controls.target);
    this.raycaster.params.Points = { threshold: Math.max(0.5, distance / 120) };
    const starHit = this.raycaster.intersectObject(this.stars)[0];
    const planetHit = this.raycaster.intersectObjects(this.planetMeshes)[0];
    let star = starHit?.index ?? null;
    let planet = planetHit ? (planetHit.object.userData.planet as number) : null;
    // from far away single stars are too small to aim at: pointing at a swarm or its planet means the planet
    const lit = star !== null && (this.starGeo.getAttribute("aState") as THREE.BufferAttribute).getX(star) > 0.5;
    if (star !== null && !lit && distance > 160 && this.focusedPlanet !== this.layout.planetOf[star]) {
      planet = planet ?? this.layout.planetOf[star];
      star = null;
    }
    if (star !== null && planet !== null) {
      const visiting = this.focusedPlanet === this.layout.planetOf[star];
      return starHit.distance < planetHit.distance - 0.5 || visiting ? { star, planet: null } : { star: null, planet };
    }
    return { star, planet };
  }

  private onMove = (e: PointerEvent) => {
    this.setPointer(e);
    const { star, planet } = this.pick();
    this.renderer.domElement.style.cursor = star !== null || planet !== null ? "pointer" : "grab";
    this.events.hoverStory(star, e.clientX, e.clientY);
    if (star !== this.hoveredStar) {
      const hover = this.starGeo.getAttribute("aHover") as THREE.BufferAttribute;
      if (this.hoveredStar !== null) hover.setX(this.hoveredStar, 0);
      if (star !== null) hover.setX(star, 1);
      hover.needsUpdate = true;
      this.hoveredStar = star;
    }
    this.events.hoverPlanet(planet === null ? null : this.layout.planets[planet], e.clientX, e.clientY);
    if (planet !== this.hoveredPlanet) {
      if (this.hoveredPlanet !== null) this.bodies[this.hoveredPlanet].hover(false);
      if (planet !== null) this.bodies[planet].hover(true);
      this.hoveredPlanet = planet;
    }
  };

  private onDown = (e: PointerEvent) => {
    this.downAt = { x: e.clientX, y: e.clientY };
    this.follow = null; // the reader takes the camera
    this.followDistance = null;
  };

  private onUp = (e: PointerEvent) => {
    if (Math.hypot(e.clientX - this.downAt.x, e.clientY - this.downAt.y) > 5) return; // a drag, not a click
    this.setPointer(e);
    const { star, planet } = this.pick();
    if (star !== null) this.events.selectStory(star);
    else if (planet !== null) this.events.selectPlanet(this.layout.planets[planet]);
  };

  private onLeave = () => {
    this.events.hoverStory(null, 0, 0);
    this.events.hoverPlanet(null, 0, 0);
  };

  // planet names: one per planet, the biggest first; a name that would cover another is hidden
  private placeLabels(): void {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    const placed: { x0: number; x1: number; y0: number; y1: number }[] = [];
    const order = [...this.layout.planets].sort((a, b) => (a.index === this.focusedPlanet ? -1 : b.index === this.focusedPlanet ? 1 : b.count - a.count));
    for (const p of order) {
      const label = this.labels[p.index];
      const c = this.worldOf(new THREE.Vector3(...p.center));
      const below = c.clone().add(new THREE.Vector3(0, -p.radius * 1.15, 0));
      const v = below.project(this.camera);
      const x = ((v.x + 1) / 2) * w, y = ((1 - v.y) / 2) * h;
      const lw = label.offsetWidth || 80, lh = 18;
      const box = { x0: x - lw / 2 - 6, x1: x + lw / 2 + 6, y0: y + 4, y1: y + 4 + lh };
      const onScreen = v.z < 1 && x > -40 && x < w + 40 && y > -20 && y < h + 20;
      const clash = placed.some((b) => box.x0 < b.x1 && box.x1 > b.x0 && box.y0 < b.y1 && box.y1 > b.y0);
      const show = onScreen && !clash && p.index !== this.focusedPlanet; // the visited planet is named in the bar below
      label.style.opacity = show ? (this.focusedPlanet === null || this.focusedPlanet === p.index ? "1" : "0.45") : "0";
      label.style.transform = `translate(${x}px, ${y + 6}px) translateX(-50%)`;
      if (show) placed.push(box);
    }
  }

  private loop = () => {
    this.frameId = requestAnimationFrame(this.loop);
    const dt = Math.min(this.clock.getDelta(), 0.1);
    const t = this.clock.elapsedTime;
    if (!this.reduceMotion) this.world.rotation.y += SPIN * dt;
    this.world.updateMatrixWorld();
    this.starMat.uniforms.uTime.value = t;

    let develop = 1;
    if (this.developStart >= 0) {
      const k = Math.min((t - this.developStart) / 3.2, 1);
      develop = 1 - Math.pow(1 - k, 3);
      if (k >= 1) this.developStart = -1;
    }
    this.starMat.uniforms.uDevelop.value = develop;
    for (const m of this.skyMats) m.uniforms.uDevelop.value = develop;
    const core = this.worldOf(new THREE.Vector3(0, 0, 0));
    for (const b of this.bodies) updatePlanet(b, core, t, develop, this.reduceMotion ? 0 : dt);

    if (this.follow) {
      const goal = this.follow();
      this.controls.target.lerp(goal, 0.07);
      if (this.followDistance !== null) {
        const dir = this.camera.position.clone().sub(this.controls.target).normalize();
        this.camera.position.lerp(this.controls.target.clone().add(dir.multiplyScalar(this.followDistance)), 0.06);
      }
    }
    this.controls.update();
    this.composer.render();
    this.placeLabels();
  };

  dispose(): void {
    cancelAnimationFrame(this.frameId);
    this.resizeObserver.disconnect();
    const el = this.renderer.domElement;
    el.removeEventListener("pointermove", this.onMove);
    el.removeEventListener("pointerdown", this.onDown);
    el.removeEventListener("pointerup", this.onUp);
    el.removeEventListener("pointerleave", this.onLeave);
    this.labels.forEach((l) => l.remove());
    this.controls.dispose();
    this.scene.traverse((o) => {
      if (o instanceof THREE.Mesh || o instanceof THREE.Points || o instanceof THREE.LineSegments) {
        o.geometry.dispose();
        (o.material as THREE.Material).dispose();
      }
    });
    this.composer.dispose();
    this.renderer.dispose();
    el.remove();
  }
}

function mulberry(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export type { Planet };
