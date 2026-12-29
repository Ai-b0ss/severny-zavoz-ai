import { existsSync, rmSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const STATIC_APP_DIR = fileURLToPath(new URL("./static_app", import.meta.url));

// The offline NASA Blue Marble pyramid (z0..z4) is optional: the globe only requests it when the
// tiles actually exist, so a checkout without them never produces an HTTP 404.
const BLUEMARBLE_PRESENT = existsSync(
  fileURLToPath(new URL("./static_app/map/tiles/bluemarble/4/15/15.webp", import.meta.url))
);

// Basin satellite tiles behind the tactical hybrid; the manifest lists exactly what is bundled
const SAT_BASINS_PRESENT = existsSync(
  fileURLToPath(new URL("./static_app/map/tiles/sat_basins/manifest.json", import.meta.url))
);

// Clean only generated SPA assets before build while preserving canonical static_app/map tiles.
function cleanBuiltAssetsOnly() {
  return {
    name: "clean-built-assets-only",
    buildStart() {
      rmSync(`${STATIC_APP_DIR}/assets`, { recursive: true, force: true });
      rmSync(`${STATIC_APP_DIR}/index.html`, { force: true });
    },
  };
}

export default defineConfig({
  plugins: [react(), cleanBuiltAssetsOnly()],
  base: "/",
  publicDir: false,
  define: {
    __BLUEMARBLE__: JSON.stringify(BLUEMARBLE_PRESENT),
    __SATBASINS__: JSON.stringify(SAT_BASINS_PRESENT),
  },
  build: {
    outDir: "static_app",
    emptyOutDir: false,
    sourcemap: false,
    chunkSizeWarningLimit: 1200,
    rollupOptions: {
      output: {
        // MapLibre v5 (globe) ships as its own long-cached chunk
        manualChunks: { maplibre: ["maplibre-gl"] },
      },
    },
  },
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8011",
      "/map": "http://127.0.0.1:8011",
      "/openapi.json": "http://127.0.0.1:8011",
    },
  },
});
