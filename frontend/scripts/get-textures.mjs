// Downloads real planet surface maps (made from NASA spacecraft images) from Solar System Scope,
// shared under Creative Commons Attribution 4.0. Run once:  node scripts/get-textures.mjs
// Each file is tried from solarsystemscope.com first, then from the same file on Wikimedia Commons.
import { mkdir, writeFile, access } from "node:fs/promises";

const FILES = [
  "2k_jupiter.jpg", "2k_saturn.jpg", "2k_saturn_ring_alpha.png", "2k_uranus.jpg", "2k_neptune.jpg",
  "2k_earth_daymap.jpg", "2k_earth_nightmap.jpg", "2k_earth_clouds.jpg", "2k_mars.jpg", "2k_moon.jpg",
  "2k_mercury.jpg", "2k_venus_surface.jpg", "2k_venus_atmosphere.jpg", "2k_ceres_fictional.jpg",
  "2k_haumea_fictional.jpg", "2k_makemake_fictional.jpg", "2k_eris_fictional.jpg",
];
const OUT = new URL("../public/textures/", import.meta.url);
const sources = (f) => [
  `https://www.solarsystemscope.com/textures/download/${f}`,
  `https://commons.wikimedia.org/wiki/Special:FilePath/Solarsystemscope_texture_${f}`,
];

await mkdir(OUT, { recursive: true });
let got = 0, missing = [];
for (const f of FILES) {
  try {
    await access(new URL(f, OUT));
    got++;
    continue; // already downloaded
  } catch {}
  let ok = false;
  for (const url of sources(f)) {
    try {
      const r = await fetch(url, { headers: { "User-Agent": "LumenAI-texture-fetch/1.0 (student portfolio project)" } });
      const type = r.headers.get("content-type") ?? "";
      if (!r.ok || !type.startsWith("image/")) continue;
      await writeFile(new URL(f, OUT), Buffer.from(await r.arrayBuffer()));
      ok = true;
      break;
    } catch {}
  }
  if (ok) { got++; console.log("  got", f); } else { missing.push(f); console.log("  couldn't get", f); }
}
await writeFile(new URL("CREDITS.txt", OUT),
  "Planet textures: Solar System Scope (https://www.solarsystemscope.com/textures/), based on NASA imagery,\n" +
  "licensed under Creative Commons Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/).\n");
console.log(`\nPlanet textures: ${got} of ${FILES.length}.` + (missing.length ? " Planets without one use the drawn look instead." : ""));
