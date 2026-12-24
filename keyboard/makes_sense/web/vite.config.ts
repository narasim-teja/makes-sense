import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

// three.js is a chunk of its own, which the embed never fetches; it is larger than Vite's default warning size.
// `bun run build:space` builds with a relative base, for serving the page from a subfolder.
export default defineConfig({ plugins: [tailwindcss()], build: { chunkSizeWarningLimit: 600 } });
