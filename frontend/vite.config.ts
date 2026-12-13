import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

// base "./" so the built site works from any folder, including GitHub Pages' /Lumen-AI/
export default defineConfig({
  base: "./",
  plugins: [react()],
  test: { environment: "node" },
});
